"""Local inspection control and reporting API."""
import asyncio
from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
from dataclasses import dataclass
from ipaddress import IPv4Address
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import threading
import time
from typing import Literal
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, ValidationError

from .demo import DemoConfig, DemoThreads, plan, roll_map

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("INSPECTION_DATA", ROOT / "data")).resolve()
ENGINE = Path(os.getenv("INSPECTION_ENGINE", ROOT / "build/inspection_engine")).resolve()
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "40000000")
MAX_UPLOAD_BYTES = 24 * 1024 * 1024
LOG = logging.getLogger(__name__)
TISSUE_SAMPLE = ROOT / "samples" / "white-tissue.png"
DEFECT_TYPES = {"black_spot": "b", "hair": "h", "damage": "d", "color_stain": "s"}
PIXEL_FORMATS = Literal["Auto", "Mono8", "BayerRG8", "BayerBG8", "BayerGR8", "BayerGB8",
                        "RGB8", "BGR8", "RGB8Packed", "BGR8Packed"]


class Recipe(BaseModel):
    black_spot: bool = True
    hair: bool = True
    damage: bool = False
    color_stain: bool = False
    spot_mm: float = Field(default=0, ge=0, le=100)
    hair_mm: float = Field(default=0, ge=0, le=10000)
    damage_mm2: float = Field(default=0, ge=0, le=1000000)
    delta_e: float = Field(default=5, gt=0, le=200)
    stain_area_mm2: float = Field(default=0, ge=0, le=1000000)
    contrast: int = Field(default=20, ge=1, le=255)
    min_area: int = Field(default=8, ge=1, le=100000)
    hair_length: int = Field(default=24, ge=2, le=10000)
    damage_area: int = Field(default=80, ge=1, le=1000000)
    reference: str = ""


class CameraEnable(BaseModel):
    enabled: bool


class LayoutGeometry(BaseModel):
    web_width_mm: float = Field(default=300, gt=0, le=100000)
    overlap_mm: float = Field(default=2, ge=0, le=1000)
    overlap_percent: float = Field(default=10, ge=0, le=75)
    color_offset_mm: float = Field(default=300, ge=0, le=10000)


class CameraLayout(LayoutGeometry):
    name: str = Field(min_length=1, max_length=80)
    profile: Literal["three", "seven"]
    cameras: list[str | None]

    def __init__(self, **values):
        if values.get("profile") == "seven":
            values = {"web_width_mm": 3000, "overlap_mm": 20, "overlap_percent": 0, **values}
        super().__init__(**values)


class CameraLayoutSelection(BaseModel):
    layout_id: str | None = None


class MvsWorkcellSettings(BaseModel):
    speed_m_min: float = Field(default=15, gt=0, le=300)
    overlap_percent: float = Field(default=10, ge=0, le=75)
    use_planned_fps: bool = False
    detect_threads: int = Field(default=1, ge=1, le=4)
    writer_threads: int = Field(default=1, ge=1, le=4)

    @property
    def speed_mm_s(self):
        return self.speed_m_min * 1000 / 60


@dataclass(frozen=True)
class MvsBatch:
    id: str
    epoch_ms: int
    settings: MvsWorkcellSettings


class CameraConfig(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    mode: Literal["gige", "card", "virtual_line"]
    area_width: int = Field(default=0, ge=0, le=32768)
    area_height: int = Field(default=0, ge=0, le=32768)
    line_width: int = Field(default=1024, ge=128, le=4096)
    line_height: int = Field(default=768, ge=128, le=8192)
    line_rate: int = Field(default=768, ge=10, le=100000)
    scan_type: Literal["area", "line"] = "area"
    line_clock: Literal["internal", "device"] = "internal"
    line_pitch_mm: float | None = Field(default=None, gt=0, le=1000)
    trigger_mode: Literal["On", "Off"] = "Off"
    line_sample: Literal["cycle", "clean", "contaminated", "torn", "stained"] = "cycle"
    line_view: Literal["full", "left", "right", "color"] = "full"
    sensor_mode: Literal["auto", "mono", "color"] = "auto"
    station_row: int = Field(default=0, ge=0, le=99)
    position_x_mm: float = Field(default=0, ge=-1000000, le=1000000)
    position_y_mm: float = Field(default=0, ge=-1000000, le=1000000)
    continuous_position: bool = False
    serial: str = Field(default="", max_length=128)
    ip: str = Field(default="", max_length=15)
    interface: str = Field(default="", max_length=128)
    pixel_format: PIXEL_FORMATS = "Auto"
    fps: float = Field(default=0, ge=0, le=240)
    exposure_us: float = Field(default=0, ge=0, le=10000000)
    gain: float = Field(default=-1, ge=-1, le=100)
    fov_width_mm: float | None = Field(default=None, gt=0, le=100000)
    fov_height_mm: float | None = Field(default=None, gt=0, le=100000)
    recipe: Recipe = Field(default_factory=Recipe)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def connect_db():
    db = sqlite3.connect(DATA / "inspection.sqlite3", timeout=5)
    db.row_factory = sqlite3.Row
    return db


def initialize():
    for directory in (DATA, DATA / "references", DATA / "runs"):
        directory.mkdir(parents=True, exist_ok=True)
    with closing(connect_db()) as db:
        db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS cameras (
                id TEXT PRIMARY KEY, config TEXT NOT NULL, revision INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY, camera_id TEXT, camera_name TEXT NOT NULL,
                created_at TEXT NOT NULL, verdict TEXT NOT NULL, run_id TEXT NOT NULL,
                revision INTEGER, recipe TEXT NOT NULL, result TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS result_sequence (
                id INTEGER PRIMARY KEY CHECK(id=1), last_id INTEGER NOT NULL
            );
            INSERT OR IGNORE INTO result_sequence SELECT 1, COALESCE(MAX(id), 0) FROM inspections;
            CREATE TABLE IF NOT EXISTS camera_layouts (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, profile TEXT NOT NULL, cameras TEXT NOT NULL,
                selected INTEGER NOT NULL DEFAULT 0 CHECK(selected IN (0, 1)), parameters TEXT NOT NULL DEFAULT '{}'
            );
            CREATE UNIQUE INDEX IF NOT EXISTS camera_layouts_selected ON camera_layouts(selected) WHERE selected=1;
            CREATE TABLE IF NOT EXISTS mvs_workcell (
                id INTEGER PRIMARY KEY CHECK(id=1), config TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS evidence_cleanup (
                run_id TEXT NOT NULL, name TEXT NOT NULL, UNIQUE(run_id, name)
            );
            CREATE INDEX IF NOT EXISTS inspections_camera ON inspections(camera_id, id);
            CREATE INDEX IF NOT EXISTS inspections_verdict ON inspections(verdict, id);
            CREATE INDEX IF NOT EXISTS inspections_date ON inspections(created_at);
        """)
        columns = {row["name"] for row in db.execute("PRAGMA table_info(cameras)")}
        with db:
            if "camera_number" not in columns:
                db.execute("ALTER TABLE cameras ADD COLUMN camera_number INTEGER")
                db.execute("UPDATE cameras SET camera_number = rowid")
            if "archived" not in columns:
                db.execute("ALTER TABLE cameras ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
            if "parameters" not in {row["name"] for row in db.execute("PRAGMA table_info(camera_layouts)")}:
                db.execute("ALTER TABLE camera_layouts ADD COLUMN parameters TEXT NOT NULL DEFAULT '{}'")
            if "enabled" not in columns:
                db.execute("ALTER TABLE cameras ADD COLUMN enabled INTEGER NOT NULL DEFAULT 0")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS camera_numbers ON cameras(camera_number)")
        db.execute("""CREATE INDEX IF NOT EXISTS inspection_roll
            ON inspections(json_extract(result, '$.roll_id'), id)
            WHERE camera_id LIKE 'demo-%'""")
        db.execute("""CREATE INDEX IF NOT EXISTS inspection_mvs_batch
            ON inspections(json_extract(result, '$.mvs_batch'), id)
            WHERE json_extract(result, '$.mvs_batch') IS NOT NULL""")


def recipe_args(recipe, virtual=False):
    enabled = "".join(code for name, code in DEFECT_TYPES.items() if getattr(recipe, name))
    if not enabled:
        raise HTTPException(422, "至少启用一种缺陷检测")
    reference = ""
    if (recipe.damage or recipe.color_stain) and (recipe.reference or not virtual):
        if not re.fullmatch(r"[0-9a-f]{32}", recipe.reference):
            raise HTTPException(422, "破损或异色检测需要上传同尺寸良品参考图")
        path = DATA / "references" / recipe.reference
        if not path.is_file():
            raise HTTPException(422, "参考图不存在")
        reference = str(path)
    return [enabled, str(recipe.contrast), str(recipe.min_area), str(recipe.hair_length),
            str(recipe.damage_area), reference]


def physical_args(recipe):
    return [str(value) for value in (recipe.spot_mm, recipe.hair_mm, recipe.damage_mm2, recipe.delta_e)]


def validate_metric(recipe, width, height):
    physical = ((recipe.black_spot and recipe.spot_mm) or (recipe.hair and recipe.hair_mm)
                or (recipe.damage and recipe.damage_mm2) or (recipe.color_stain and recipe.stain_area_mm2))
    if physical and not (width and height):
        raise HTTPException(422, "毫米阈值需要配置完整的横向和纵向标定")


RESULT_FIELDS = """inspections.*,
    (SELECT camera_number FROM cameras WHERE cameras.id = inspections.camera_id) AS camera_number"""


def result_row(row):
    result = json.loads(row["result"])
    legacy_image = result.pop("evidence", "")
    for index, defect in enumerate(result["defects"]):
        if defect.get("image") or legacy_image:
            defect["image"] = f"/api/results/{row['id']}/image/{index}"
        if defect.get("original_image"):
            defect["original_image"] = f"/api/results/{row['id']}/image/{index}/original"
    return {"id": row["id"], "camera_id": row["camera_id"], "camera_name": row["camera_name"],
            "camera_number": row["camera_number"], "session": row["run_id"],
            "created_at": row["created_at"], "revision": row["revision"],
            "recipe": json.loads(row["recipe"]), **result,
            "evidence": result["defects"][0].get("image") if result["defects"] else None}


result_write_lock = threading.Lock()


def save_result(camera_id, camera_name, revision, recipe, run_id, result):
    with result_write_lock, closing(connect_db()) as db, db:
        db.execute("UPDATE result_sequence SET last_id = last_id + 1 WHERE id = 1")
        result_id = db.execute("SELECT last_id FROM result_sequence WHERE id = 1").fetchone()[0]
        db.execute("""
            INSERT INTO inspections(id, camera_id, camera_name, created_at, verdict, run_id, revision, recipe, result)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (result_id, camera_id, camera_name, now(), result["verdict"], run_id, revision,
              json.dumps(recipe.dict()), json.dumps(result)))
        return result_row(db.execute(f"SELECT {RESULT_FIELDS} FROM inspections WHERE id=?", (result_id,)).fetchone())


def engine_command(args, timeout):
    try:
        process = subprocess.run([str(ENGINE), *args], capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise HTTPException(503, "检测引擎不存在，请先编译") from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "检测引擎处理超时") from exc
    if process.returncode:
        raise HTTPException(422, process.stderr.strip()[-700:] or "检测引擎执行失败")
    try:
        return json.loads(process.stdout)
    except ValueError as exc:
        raise HTTPException(502, "检测引擎返回无效响应") from exc


class CameraRun:
    def __init__(self, camera_id, config, revision, demo=None, mvs_batch=None, camera_number=None):
        self.camera_id, self.config, self.revision = camera_id, config, revision
        self.demo = demo
        self.mvs_batch = mvs_batch
        self.camera_number = camera_number
        self.requested_threads = demo[1].counts() if demo else None
        self.actual_threads = None
        self.actual_fps = None
        self.actual_detect_fps = None
        self.actual_output_fps = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name=f"camera-{camera_id}", daemon=True)
        self.process = None
        self.control_lock = threading.Lock()
        self.state = "connecting"
        self.error = ""
        self.frame = None
        self.frame_size = None
        self.latest_ng = None
        self.metrics = {}
        self.db_errors = 0
        self.db_saved = 0

    def request_stop(self):
        with self.control_lock:
            if self.stop.is_set():
                return
            self.stop.set()
            process = self.process
            if process and process.poll() is None:
                process.terminate()
                if process.stdin is not None:
                    process.stdin.close()
                timer = threading.Timer(3, process.kill)
                timer.daemon = True
                timer.start()

    def trigger(self):
        with self.control_lock:
            process = self.process
            if (self.config.mode != "virtual_line" or self.state != "waiting_trigger" or
                    self.stop.is_set() or not process or process.poll() is not None):
                raise HTTPException(409, "请等待线阵仿真相机进入待触发状态")
            try:
                process.stdin.write("trigger\n")
                process.stdin.flush()
            except (OSError, ValueError) as exc:
                raise HTTPException(409, "采集进程当前无法触发") from exc
            self.state = "assembling"

    def demo_args(self, path=""):
        camera, settings, epoch, _ = self.demo
        return [str(path), str(TISSUE_SAMPLE), *map(str, (
            camera["width"], camera["height"], camera["fps"], settings.speed_m_min * 1000 / 60,
            epoch, camera["fov_width_mm"], camera["fov_height_mm"], camera["x_mm"],
            camera["offset_mm"], camera["row"], settings.detect_delay_ms,
            settings.write_delay_ms, settings.drop_every))]

    def change_threads(self, requested):
        with self.control_lock:
            if self.stop.is_set():
                return
            self.requested_threads = requested
            self.send_threads()

    def send_threads(self):
        process = self.process
        if process is None or process.poll() is not None:
            return
        try:
            process.stdin.write("threads " + " ".join(map(str, self.requested_threads)) + "\n")
            process.stdin.flush()
        except (OSError, ValueError):
            # A restarting process gets the requested count at spawn.
            pass

    def run(self):
        cfg = self.config
        virtual = cfg.mode == "virtual_line"
        args = recipe_args(cfg.recipe, virtual or self.demo is not None)
        triggered = virtual and cfg.trigger_mode == "On"
        scan = "line_" + cfg.line_clock if cfg.scan_type == "line" else "area"
        width_mm, height_mm = effective_fov(cfg)
        fov = [str(width_mm or 0), str(height_mm or 0)]
        placement = [str(cfg.position_x_mm), str(cfg.position_y_mm), str(cfg.station_row)]
        thresholds = physical_args(cfg.recipe)
        while not self.stop.is_set():
            run_id = uuid4().hex
            path = DATA / "runs" / run_id
            previous_metrics = {}
            previous_sample = None
            previous_counts = None
            self.actual_fps = self.actual_detect_fps = self.actual_output_fps = None
            self.actual_threads = None
            self.metrics = {}
            try:
                path.mkdir()
                command = ["capture", cfg.mode, cfg.serial, cfg.ip, cfg.interface, cfg.pixel_format,
                           str(path), str(cfg.fps), str(cfg.exposure_us), str(cfg.gain), *args,
                           scan, str(cfg.line_width if scan != "area" else cfg.area_width),
                           str(cfg.line_height if scan != "area" else cfg.area_height), str(cfg.line_rate), *fov, *thresholds,
                           *placement, str(int(cfg.continuous_position and cfg.scan_type == "line"))]
                if self.mvs_batch:
                    settings = self.mvs_batch.settings
                    command += list(map(str, (settings.speed_mm_s if scan == "area" else 0, self.mvs_batch.epoch_ms,
                                              settings.detect_threads, settings.writer_threads)))
                if virtual:
                    command = ["virtual-line", str(cfg.line_width), str(cfg.line_height),
                               str(cfg.line_rate), cfg.trigger_mode, str(path),
                               str(TISSUE_SAMPLE), cfg.line_sample, *args, *fov, *thresholds,
                               cfg.line_view, *placement]
                if self.demo:
                    initial_threads = self.requested_threads
                    command = ["virtual-area", *self.demo_args(path), *args, *thresholds, *map(str, initial_threads), str(self.demo[1].workcell)]
                command.append(str(cfg.recipe.stain_area_mm2))
                with (path / "camera.log").open("w+") as log:
                    with subprocess.Popen([str(ENGINE), *command], stdout=subprocess.PIPE, stderr=log,
                                          stdin=subprocess.PIPE if virtual or self.demo else None,
                                          text=True) as process:
                        with self.control_lock:
                            self.process = process
                            if self.demo and self.requested_threads != initial_threads and not self.stop.is_set():
                                self.send_threads()
                        try:
                            if self.stop.is_set():
                                break
                            for line in process.stdout:
                                result = json.loads(line)
                                if result.get("event") == "metrics":
                                    metrics = result["metrics"]
                                    sample = metrics["sample_time_ms"] / 1000
                                    counts = (metrics["received"], metrics["detected"], metrics["output"])
                                    if previous_sample is not None and sample - previous_sample >= .5:
                                        interval = sample - previous_sample
                                        self.actual_fps, self.actual_detect_fps, self.actual_output_fps = (
                                            (current - prior) / interval for current, prior in zip(counts, previous_counts))
                                        previous_sample, previous_counts = sample, counts
                                    elif previous_sample is None:
                                        previous_sample, previous_counts = sample, counts
                                    self.metrics = metrics
                                    losses = {key: metrics[key] - previous_metrics.get(key, 0)
                                              for key in LOSS_COUNTERS
                                              if metrics.get(key, 0) > previous_metrics.get(key, 0)}
                                    if losses:
                                        save_result(self.camera_id, cfg.name, self.revision, cfg.recipe, run_id,
                                                    {"verdict": "INCOMPLETE", "reason": "pipeline_loss",
                                                     "missing_frames": sum(losses.values()),
                                                     "losses": losses, "defects": [],
                                                     **self.run_metadata()})
                                        self.db_saved += 1
                                    previous_metrics = metrics
                                    continue
                                if result.get("event") == "threads":
                                    self.actual_threads = result["counts"]
                                    continue
                                if result.get("event") == "ready":
                                    with self.control_lock:
                                        self.state = "waiting_trigger" if triggered else "capturing"
                                        self.error = ""
                                    continue
                                result.update(self.run_metadata())
                                saved = save_result(self.camera_id, cfg.name, self.revision, cfg.recipe, run_id, result)
                                if self.demo and saved["verdict"] == "NG" and (
                                        self.latest_ng is None or saved["frame"] >= self.latest_ng["frame"]):
                                    image = next((d["image"] for d in saved["defects"] if d.get("image")), None)
                                    if image:
                                        self.latest_ng = {"id": saved["id"], "frame": saved["frame"], "image": image}
                                self.db_saved += 1
                                if self.frame is None or result["frame"] >= self.frame:
                                    self.frame = result["frame"]
                                self.frame_size = (result["width"], result["height"])
                                with self.control_lock:
                                    if not self.stop.is_set():
                                        self.state = "waiting_trigger" if triggered else "capturing"
                                        self.error = ""
                        finally:
                            if process.poll() is None:
                                process.terminate()
                                try:
                                    process.wait(timeout=3)
                                except subprocess.TimeoutExpired:
                                    process.kill()
                            self.process = None
                    log.seek(0)
                    if not self.stop.is_set():
                        raise RuntimeError(log.read()[-700:].strip() or "采集进程已退出")
            except Exception as exc:
                if isinstance(exc, sqlite3.Error):
                    self.db_errors += 1
                if self.stop.is_set():
                    break
                self.state, self.error = "reconnecting", str(exc)
                try:
                    save_result(self.camera_id, cfg.name, self.revision, cfg.recipe, run_id,
                                {"verdict": "INCOMPLETE", "reason": self.error, "defects": [], **self.run_metadata()})
                except sqlite3.Error:
                    LOG.exception("Cannot persist camera error")
                self.frame = None
                self.stop.wait(3)
        self.state = "stopped"

    def run_metadata(self):
        if self.mvs_batch:
            return {"mvs_batch": self.mvs_batch.id, "camera_number": self.camera_number}
        if self.demo is None:
            return {}
        camera, settings, _, roll_id = self.demo
        return {"roll_id": roll_id, "camera_number": camera["number"], "workcell": settings.workcell}

    def public(self):
        return {"state": self.state, "error": self.error, "frame": self.frame,
                "frame_size": self.frame_size, "metrics": self.metrics, "actual_fps": self.actual_fps,
                "command_fps": self.config.fps,
                "threads": self.actual_threads, "actual_detect_fps": self.actual_detect_fps,
                "actual_output_fps": self.actual_output_fps,
                "db_errors": self.db_errors, "db_saved": self.db_saved}


LOSS_COUNTERS = ("frame_gaps", "incomplete", "convert_errors", "pool_drops", "capture_drops", "writer_drops")
runs = {}
mvs_batch = None
demo_workers = []
jobs_lock = threading.Lock()
replay_slots = threading.BoundedSemaphore(2)


@asynccontextmanager
async def lifespan(app):
    initialize()
    cleanup = asyncio.create_task(asyncio.to_thread(cleanup_evidence))
    try:
        yield
    finally:
        await stop_runs()
        await cleanup


async def stop_runs():
    with jobs_lock:
        active = [*runs.values(), *demo_workers]
        for run in active:
            run.request_stop()
    # Each subprocess has a bounded image read and can be killed during teardown.
    await asyncio.to_thread(lambda: [run.thread.join(timeout=5) for run in active])


app = FastAPI(title="ai-inspection", lifespan=lifespan)


@app.post("/api/demo/plan")
def demo_plan(settings: DemoConfig):
    return plan(settings)


@app.post("/api/demo/start")
def demo_start(settings: DemoConfig):
    geometry = plan(settings)
    with jobs_lock:
        if any(worker.thread.is_alive() for worker in demo_workers):
            raise HTTPException(409, "请先停止当前仿真")
        workers = []
        epoch = time.monotonic_ns() // 1_000_000 + 2000
        roll_id = uuid4().hex
        for camera in geometry["cameras"]:
            mono = camera["row"] == 1
            recipe = Recipe(black_spot=mono, hair=mono, damage=mono, color_stain=not mono,
                            spot_mm=.2, hair_mm=5, damage_mm2=1, delta_e=5, stain_area_mm2=1, contrast=35)
            config = CameraConfig(name=f"{settings.workcell} mm · {camera['name']}", mode="gige",
                                  fov_width_mm=camera["fov_width_mm"], fov_height_mm=camera["fov_height_mm"],
                                  recipe=recipe)
            camera_id = f"demo-{settings.profile}-{camera['number']}"
            if settings.workcell == 3000:
                camera_id = f"demo-3000-{settings.profile}-{camera['number']}"
            workers.append(CameraRun(camera_id, config, 1,
                                     (camera, settings, epoch, roll_id)))
        demo_workers[:] = workers
        try:
            for worker in workers:
                worker.thread.start()
        except RuntimeError:
            for worker in workers:
                worker.request_stop()
            raise
    return {"roll_id": roll_id, **geometry}


@app.post("/api/demo/threads")
def demo_threads(settings: DemoThreads, roll_id: str):
    with jobs_lock:
        if not any(w.demo[3] == roll_id and w.thread.is_alive() and not w.stop.is_set() for w in demo_workers):
            raise HTTPException(409, "当前卷已停止，请重新启动仿真")
        for worker in demo_workers:
            worker.change_threads(settings.counts())
    return {"requested": settings.counts()}


@app.post("/api/demo/stop")
def demo_stop():
    with jobs_lock:
        for worker in demo_workers:
            worker.request_stop()
    return {"stopping": True}


@app.get("/api/demo")
def demo_status(workcell: int | None = None):
    with jobs_lock:
        workers = list(demo_workers)
    if not workers:
        return {"active": False, "roll_id": None, "cameras": [], "defects": [], "gaps": []}
    _, settings, _, roll_id = workers[0].demo
    if workcell is not None and settings.workcell != workcell:
        active_elsewhere = settings.workcell if any(w.thread.is_alive() for w in workers) else None
        return {"active": False, "active_elsewhere": active_elsewhere, "roll_id": None,
                "cameras": [], "defects": [], "gaps": []}
    cameras = [{**worker.demo[0], **worker.public(), "latest_ng": worker.latest_ng} for worker in workers]
    evidence_ids = [c["latest_ng"]["id"] for c in cameras if c["latest_ng"]]
    with closing(connect_db()) as db:
        existing = set()
        if evidence_ids:
            placeholders = ",".join("?" for _ in evidence_ids)
            existing = {row["id"] for row in db.execute(
                f"SELECT id FROM inspections WHERE id IN ({placeholders})", evidence_ids)}
        recent = db.execute("""SELECT id, result FROM inspections
            WHERE camera_id LIKE 'demo-%' AND json_extract(result, '$.roll_id') = ?
            ORDER BY id DESC LIMIT 3000""", (roll_id,)).fetchall()
    for camera in cameras:
        candidate = camera["latest_ng"]
        if candidate and candidate["id"] not in existing:
            camera["latest_ng"] = None
    mapped = roll_map(((r["id"], json.loads(r["result"])) for r in recent), cameras)
    return {"active": any(w.thread.is_alive() for w in workers), "roll_id": roll_id,
            "settings": settings.dict(), "requested_threads": workers[0].requested_threads,
            "cameras": cameras, **mapped}


def camera_row(camera_id):
    with closing(connect_db()) as db:
        row = db.execute("SELECT * FROM cameras WHERE id=? AND archived=0", (camera_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "相机不存在")
    return row


def public_camera(row):
    run = runs.get(row["id"])
    config = json.loads(row["config"])
    config.setdefault("scan_type", "area")
    if config["mode"] == "virtual_line":
        config["scan_type"] = "line"
        config.setdefault("trigger_mode", "Off")
        config.setdefault("line_sample", "cycle")
    config.setdefault("line_rate", 768)
    config.setdefault("line_width", 1024)
    config.setdefault("line_height", 768)
    config.setdefault("line_clock", "internal")
    typed = CameraConfig(**config)
    config = typed.dict()
    _, height_mm = effective_fov(typed)
    return {"id": row["id"], "camera_number": row["camera_number"], "revision": row["revision"],
            "effective_height_mm": height_mm, "enabled": bool(row["enabled"]), **config,
            **(run.public() if run else {"state": "stopped", "error": "", "frame": None})}


@app.get("/api/health")
def health():
    return {"status": "ok", "engine_available": ENGINE.is_file()}


def device_matches(device, camera):
    return device["mode"] == camera["mode"] and all(
        not camera[key] or camera[key] == device[key] for key in ("serial", "ip", "interface")
    )


@app.get("/api/devices/discovered")
def discover():
    with jobs_lock, closing(connect_db()) as db:
        rows = list(db.execute("SELECT * FROM cameras"))
        registered = [public_camera(row) for row in rows if not row["archived"]]
        archived = [json.loads(row["config"]) for row in rows if row["archived"]]
    virtual = [{
        "mode": "virtual_line", "scan_type": "line", "model": camera["name"], "serial": "", "ip": "",
        "interface": "", "camera_id": camera["id"], "camera_number": camera["camera_number"],
        "width": camera["line_width"], "height": camera["line_height"], "line_rate": camera["line_rate"],
        "sensor_mode": camera["sensor_mode"], "line_view": camera["line_view"],
        "fov_width_mm": camera.get("fov_width_mm"), "fov_height_mm": camera["effective_height_mm"],
    } for camera in registered if camera["mode"] == "virtual_line"]
    try:
        hardware = engine_command(["discover"], 20)
    except HTTPException:
        if not virtual:
            raise
        LOG.warning("MVS discovery unavailable; returning configured virtual line cameras")
        return virtual

    devices = list(virtual)
    for device in hardware:
        matching = next((camera for camera in registered if device_matches(device, camera)), None)
        if not matching and any(
            old["mode"] == device["mode"] and old.get("serial") and old["serial"] == device["serial"]
            for old in archived
        ):
            continue
        if matching:
            device.update(camera_id=matching["id"], camera_number=matching["camera_number"],
                          scan_type=matching["scan_type"], fov_width_mm=matching.get("fov_width_mm"),
                          fov_height_mm=matching["effective_height_mm"])
            if matching["scan_type"] == "line":
                device["line_rate"] = matching["line_rate"] if matching["line_clock"] == "internal" else None
            if matching.get("frame_size") and matching["state"] == "capturing":
                device["width"], device["height"] = matching["frame_size"]
                device.pop("query_error", None)
        devices.append(device)
    return devices

@app.get("/api/cameras")
def camera_list():
    with closing(connect_db()) as db, jobs_lock:
        return [public_camera(row) for row in db.execute("SELECT * FROM cameras WHERE archived=0 ORDER BY camera_number")]


def effective_fov(config):
    height = config.fov_height_mm
    if (config.mode == "virtual_line" or config.scan_type == "line") and config.line_pitch_mm:
        if config.fov_width_mm:
            height = config.line_pitch_mm * config.line_height
    return config.fov_width_mm, height


def validate_camera(config):
    virtual = config.mode == "virtual_line"
    if virtual:
        config.scan_type = "line"
        config.sensor_mode = "color" if config.line_view == "color" else "mono"
        if config.sensor_mode == "color" and config.line_sample not in ("cycle", "clean", "stained"):
            raise HTTPException(422, "彩色视角请选择轮播、良品或异色脏污")
        if config.sensor_mode == "mono" and config.line_sample == "stained":
            raise HTTPException(422, "异色脏污样例需使用彩色视角")
    recipe = config.recipe
    if config.sensor_mode == "mono" and recipe.color_stain:
        raise HTTPException(422, "黑白相机的配方不能启用异色检测")
    if config.sensor_mode == "color" and (recipe.black_spot or recipe.hair or recipe.damage):
        raise HTTPException(422, "本工位的彩色配方仅启用异色检测")
    if recipe.color_stain and config.pixel_format == "Mono8" and not virtual:
        raise HTTPException(422, "异色检测需要 Bayer 或 RGB/BGR 彩色图像")
    recipe_args(recipe, virtual)
    width, height = effective_fov(config)
    validate_metric(recipe, width, height)
    if (width is None) != (height is None):
        raise HTTPException(422, "请同时填写标定视野的宽和高")
    if config.mode == "virtual_line":
        config.serial = config.ip = config.interface = ""
        config.scan_type = "line"
        config.pixel_format = "BGR8" if config.sensor_mode == "color" else "Mono8"
        return
    if config.mode == "gige":
        try:
            if config.ip:
                config.ip = str(IPv4Address(config.ip))
        except ValueError as exc:
            raise HTTPException(422, "需要有效的 IPv4 地址") from exc
        if not config.ip and not config.serial:
            raise HTTPException(422, "请填写 GigE IP 或序列号")
        config.interface = ""
    else:
        if not config.interface or not config.serial:
            raise HTTPException(422, "采集卡相机需要接口 ID 和序列号")
        config.ip = ""


def save_camera(config, camera_id=None, revision=None):
    validate_camera(config)
    with jobs_lock, closing(connect_db()) as db, db:
        run = runs.get(camera_id)
        if run and run.thread.is_alive():
            raise HTTPException(409, "请先停止采集，再修改相机配置")
        records = db.execute("SELECT * FROM cameras WHERE archived=0").fetchall()
        for row in records:
            if row["id"] == camera_id:
                continue
            other = json.loads(row["config"])
            if other["mode"] != config.mode:
                continue
            same_serial = config.serial and config.serial == other["serial"]
            same_ip = config.ip and config.ip == other["ip"]
            same_binding = ((same_serial or same_ip) if config.mode == "gige"
                            else (same_serial and config.interface == other["interface"]))
            if same_binding:
                raise HTTPException(409, "该相机已绑定到其他配置")
        if camera_id is None:
            camera_id = uuid4().hex
            db.execute("""
                INSERT INTO cameras(id, config, revision, camera_number)
                SELECT ?, ?, 1, COALESCE(MAX(camera_number), 0) + 1 FROM cameras
            """, (camera_id, config.json()))
        else:
            layout = load_layout(db)
            if layout and camera_id in layout["cameras"]:
                role = layout_roles(layout["profile"])[layout["cameras"].index(camera_id)]
                if (config.mode == "virtual_line" or config.sensor_mode not in ("auto", role)
                        or (role == "color" and config.pixel_format == "Mono8")):
                    raise HTTPException(409, "此相机正在已选用布局中，请先取消选用布局")
            cursor = db.execute("""UPDATE cameras SET config=?, revision=revision+1,
                                enabled=CASE WHEN json_extract(config, '$.mode') <> ? THEN 0 ELSE enabled END
                                WHERE id=? AND revision=? AND archived=0""",
                                (config.json(), config.mode, camera_id, revision))
            if cursor.rowcount == 0:
                raise HTTPException(409, "相机不存在或配置版本已更新，请刷新页面")
        return public_camera(db.execute("SELECT * FROM cameras WHERE id=?", (camera_id,)).fetchone())


@app.post("/api/cameras", status_code=201)
def create_camera(config: CameraConfig):
    return save_camera(config)


@app.put("/api/cameras/{camera_id}")
def update_camera(camera_id: str, config: CameraConfig, revision: int):
    return save_camera(config, camera_id, revision)


@app.patch("/api/cameras/{camera_id}/enabled")
def enable_camera(camera_id: str, settings: CameraEnable):
    with jobs_lock, closing(connect_db()) as db, db:
        row = db.execute("SELECT * FROM cameras WHERE id=? AND archived=0", (camera_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "相机不存在")
        run = runs.get(camera_id)
        if not settings.enabled and run and run.thread.is_alive():
            page = "设备配置" if json.loads(row["config"])["mode"] == "virtual_line" else "MVS 相机"
            raise HTTPException(409, f"请先在「{page}」停止采集")
        db.execute("UPDATE cameras SET enabled=? WHERE id=?", (int(settings.enabled), camera_id))
        return public_camera(db.execute("SELECT * FROM cameras WHERE id=?", (camera_id,)).fetchone())


def layout_roles(profile):
    mono, color = (2, 1) if profile == "three" else (4, 3)
    return ["mono"] * mono + ["color"] * color


def hardware_rows(db):
    return db.execute("""SELECT * FROM cameras WHERE archived=0
        AND json_extract(config, '$.mode') <> 'virtual_line'
        ORDER BY json_extract(config, '$.station_row'),
                 json_extract(config, '$.position_x_mm'), camera_number""").fetchall()


def load_layout(db, layout_id=None):
    row = (db.execute("SELECT * FROM camera_layouts WHERE selected=1").fetchone() if layout_id is None else
           db.execute("SELECT * FROM camera_layouts WHERE id=?", (layout_id,)).fetchone())
    return layout_public(row) if row else None


def layout_public(row):
    settings = CameraLayout(name=row["name"], profile=row["profile"], cameras=json.loads(row["cameras"]),
                            **json.loads(row["parameters"]))
    return {"id": row["id"], "selected": bool(row["selected"]), **settings.dict()}


def require_idle_mvs():
    if any(run.mvs_batch and run.thread.is_alive() for run in runs.values()):
        raise HTTPException(409, "请停止所有 MVS 采集后再修改正在使用的布局")


def validate_layout(layout, rows, require_complete=False):
    roles = layout_roles(layout.profile)
    if len(layout.cameras) != len(roles):
        raise HTTPException(422, f"此模式需要 {len(roles)} 个相机位")
    if layout.overlap_mm >= layout.web_width_mm / roles.count("mono"):
        raise HTTPException(422, "横向搭接必须小于黑白排的单机名义覆盖宽度")
    cameras = {r["id"]: CameraConfig.parse_raw(r["config"]) for r in rows}
    used = set()
    for camera_id, role in zip(layout.cameras, roles):
        if camera_id is None:
            if require_complete:
                raise HTTPException(409, "请先为所有相机位绑定 MVS 相机")
            continue
        if camera_id in used:
            raise HTTPException(422, "同一布局中相机不能重复")
        used.add(camera_id)
        if camera_id not in cameras:
            raise HTTPException(422, "布局只支持已保存的 MVS 相机")
        config = cameras[camera_id]
        if config.sensor_mode not in ("auto", role):
            raise HTTPException(422, f"{config.name} 的黑白／彩色模式与该位置不符")
        if role == "color" and config.pixel_format == "Mono8":
            raise HTTPException(422, f"{config.name} 当前为 Mono8，不能用于彩色位置")


def selected_mvs_cameras(db):
    layout = load_layout(db)
    rows = hardware_rows(db)
    if layout:
        by_id = {row["id"]: row for row in rows}
        rows = [by_id[camera_id] for camera_id in layout["cameras"] if camera_id in by_id]
    return layout, rows


@app.get("/api/camera-layouts")
def list_camera_layouts():
    with closing(connect_db()) as db:
        layouts = [layout_public(r) for r in db.execute("SELECT * FROM camera_layouts ORDER BY name, id")]
        cameras = [public_camera(row) for row in hardware_rows(db)]
    return {"layouts": layouts, "cameras": cameras}


def save_camera_layout(config, layout_id=None):
    global mvs_batch
    with jobs_lock, closing(connect_db()) as db, db:
        old = load_layout(db, layout_id) if layout_id else None
        if layout_id and old is None:
            raise HTTPException(404, "布局不存在")
        validate_layout(config, hardware_rows(db), require_complete=bool(old and old["selected"]))
        if old and old["selected"]:
            require_idle_mvs()
        if not config.name.strip():
            raise HTTPException(422, "请输入布局名称")
        parameters = config.json(include=set(LayoutGeometry.__fields__))
        fields = (config.name.strip(), config.profile, json.dumps(config.cameras), parameters)
        if layout_id:
            db.execute("UPDATE camera_layouts SET name=?, profile=?, cameras=?, parameters=? WHERE id=?", (*fields, layout_id))
        else:
            layout_id = uuid4().hex
            db.execute("INSERT INTO camera_layouts(id,name,profile,cameras,parameters) VALUES(?,?,?,?,?)", (layout_id, *fields))
        if old and old["selected"]:
            mvs_batch = None
        return load_layout(db, layout_id)


@app.post("/api/camera-layouts", status_code=201)
def create_camera_layout(config: CameraLayout):
    return save_camera_layout(config)


@app.put("/api/camera-layouts/{layout_id}")
def update_camera_layout(layout_id: str, config: CameraLayout):
    return save_camera_layout(config, layout_id)


@app.put("/api/camera-layout-selection")
def select_camera_layout(selection: CameraLayoutSelection):
    global mvs_batch
    with jobs_lock, closing(connect_db()) as db, db:
        if selection.layout_id:
            layout = load_layout(db, selection.layout_id)
            if layout is None:
                raise HTTPException(404, "布局不存在")
            validate_layout(CameraLayout(**layout), hardware_rows(db), require_complete=True)
        else:
            layout = None
        current = load_layout(db)
        if (current and current["id"]) != selection.layout_id:
            require_idle_mvs()
            db.execute("UPDATE camera_layouts SET selected=0 WHERE selected=1")
            if layout:
                db.execute("UPDATE camera_layouts SET selected=1 WHERE id=?", (layout["id"],))
            mvs_batch = None
        return {"layout": load_layout(db)}


def layout_position(layout, camera_id):
    if not layout or camera_id not in layout["cameras"]:
        return None
    roles = layout_roles(layout["profile"])
    index = layout["cameras"].index(camera_id)
    role = roles[index]
    color = role == "color"
    ordinal = roles[:index].count(role)
    count = roles.count(role)
    width = layout["web_width_mm"] / count
    pad = layout["overlap_mm"] / 2
    left = max(0.0, ordinal * width - pad)
    right = min(layout["web_width_mm"], (ordinal + 1) * width + pad)
    return {"station_row": 2 if color else 1, "position_x_mm": left,
            "position_y_mm": layout["color_offset_mm"] if color else 0,
            "fov_width_mm": right - left}


def effective_mvs_settings(settings, layout):
    return settings.copy(update={"overlap_percent": layout["overlap_percent"]}) if layout else settings


def mvs_settings(db):
    row = db.execute("SELECT config FROM mvs_workcell WHERE id=1").fetchone()
    return MvsWorkcellSettings.parse_raw(row["config"]) if row else MvsWorkcellSettings()


def planned_fps(config, settings):
    if config.scan_type != "area" or not config.fov_height_mm:
        return None
    minimum = settings.speed_mm_s / (config.fov_height_mm * (1 - settings.overlap_percent / 100))
    return math.ceil(minimum * 10) / 10


def prepare_camera(row, settings=None, layout=None):
    cfg = CameraConfig.parse_raw(row["config"])
    position = layout_position(layout, row["id"])
    if position and cfg.fov_height_mm is not None:
        cfg = cfg.copy(update=position)
    if not row["enabled"]:
        raise HTTPException(409, "请先在「设备配置」启用此相机")
    if not ENGINE.is_file():
        raise HTTPException(503, "检测引擎不存在，请先编译")
    validate_camera(cfg)
    if settings and settings.use_planned_fps:
        target = planned_fps(cfg, settings)
        if target is not None:
            if target > 240:
                raise HTTPException(422, f"{cfg.name} 的计算帧率超过 240 FPS")
            cfg.fps = target
    return cfg


def current_mvs_batch(settings):
    global mvs_batch
    if not any(run.mvs_batch and run.thread.is_alive() for run in runs.values()):
        mvs_batch = MvsBatch(uuid4().hex, time.monotonic_ns() // 1_000_000, settings)
    return mvs_batch


def launch_camera(row, config, batch=None):
    run = CameraRun(row["id"], config, row["revision"], mvs_batch=batch, camera_number=row["camera_number"])
    runs[row["id"]] = run
    run.thread.start()


@app.get("/api/camera-run")
def camera_run_status():
    with jobs_lock, closing(connect_db()) as db:
        settings = mvs_settings(db)
        batch = mvs_batch
        active = any(run.mvs_batch and run.thread.is_alive() for run in runs.values())
        layout, assigned = selected_mvs_cameras(db)
        effective = effective_mvs_settings(settings, layout)
        rows = [row for row in assigned if row["enabled"]]
        cameras = [public_camera(row) for row in rows]
        unavailable = [json.loads(row["config"])["name"] for row in assigned if not row["enabled"]]
        if layout and len(assigned) < len(layout["cameras"]):
            unavailable.append("有布局成员未配置或已改为仿真")
        for camera, row in zip(cameras, rows):
            camera["planned_fps"] = planned_fps(CameraConfig.parse_raw(row["config"]), effective)
            camera["layout_position"] = layout_position(layout, row["id"]) if camera["fov_height_mm"] is not None else None
        results, mapped = [], {"defects": [], "gaps": []}
        counts = {"OK": 0, "NG": 0, "INCOMPLETE": 0}
        if batch and cameras:
            # Keep this view scoped to enabled cameras in the current MVS run.
            ids = [camera["id"] for camera in cameras]
            marks = ",".join("?" for _ in ids)
            condition = f"json_extract(result, '$.mvs_batch') = ? AND camera_id IN ({marks})"
            recent = [(row["id"], json.loads(row["result"])) for row in db.execute(
                f"SELECT id, result FROM inspections WHERE {condition} ORDER BY id DESC LIMIT 3000", (batch.id, *ids))]
            results = [result_row(row) for row in db.execute(
                f"""SELECT {RESULT_FIELDS} FROM inspections WHERE {condition} AND verdict <> 'OK'
                    ORDER BY id DESC LIMIT 30""", (batch.id, *ids))]
            for _, result in recent:
                counts[result["verdict"]] += 1
            mapped = roll_map(recent,
                              [{**c, "number": c["camera_number"]} for c in cameras if c["fov_height_mm"]], merge=False)
    return {"settings": settings.dict(), "active": active, "batch": batch.id if batch else None,
            "cameras": cameras, "layout": layout, "unavailable": unavailable,
            "effective_overlap_percent": effective.overlap_percent,
            "results": results, "recent_counts": counts, **mapped}


@app.put("/api/camera-run/settings")
def set_camera_run_settings(settings: MvsWorkcellSettings):
    with jobs_lock, closing(connect_db()) as db, db:
        if any(run.mvs_batch and run.thread.is_alive() for run in runs.values()):
            raise HTTPException(409, "请停止所有 MVS 相机后再修改工位参数")
        db.execute("""INSERT INTO mvs_workcell(id, config) VALUES(1, ?)
                      ON CONFLICT(id) DO UPDATE SET config=excluded.config""", (settings.json(),))
    return settings


@app.post("/api/camera-run/{action}")
def control_camera_run(action: Literal["start", "stop"]):
    with jobs_lock, closing(connect_db()) as db:
        layout, assigned = selected_mvs_cameras(db)
        if action == "start" and layout:
            validate_layout(CameraLayout(**layout), hardware_rows(db), require_complete=True)
            unavailable = [json.loads(row["config"])["name"] for row in assigned if not row["enabled"]]
            if unavailable:
                raise HTTPException(409, "请先启用布局成员：" + "、".join(unavailable))
        rows = [row for row in assigned if row["enabled"]]
        if action == "stop":
            for row in rows:
                run = runs.get(row["id"])
                if run:
                    run.request_stop()
            return {"count": len(rows)}
        if not rows:
            raise HTTPException(409, "请先启用至少一台 MVS 相机")
        settings = effective_mvs_settings(mvs_settings(db), layout)
        pending = []
        for row in rows:
            run = runs.get(row["id"])
            if run and run.thread.is_alive():
                if run.stop.is_set():
                    raise HTTPException(409, "部分相机正在停止，请稍后启动")
                continue
            pending.append((row, prepare_camera(row, settings, layout)))
        if pending:
            batch = current_mvs_batch(settings)
            for row, config in pending:
                launch_camera(row, config, batch)
        return {"count": len(pending)}


@app.post("/api/cameras/{camera_id}/{action}")
def control_camera(camera_id: str, action: Literal["start", "stop", "trigger"]):
    with jobs_lock:
        row = camera_row(camera_id)
        run = runs.get(camera_id)
        if action == "trigger":
            if not run:
                raise HTTPException(409, "请先启动线阵仿真相机")
            run.trigger()
        elif action == "start":
            if run and run.thread.is_alive() and run.stop.is_set():
                raise HTTPException(409, "采集正在停止，请稍后再启动")
            if not run or not run.thread.is_alive():
                settings = layout = None
                if json.loads(row["config"])["mode"] != "virtual_line":
                    with closing(connect_db()) as db:
                        layout = load_layout(db)
                        settings = effective_mvs_settings(mvs_settings(db), layout)
                        if layout and camera_id not in layout["cameras"]:
                            raise HTTPException(409, "此相机不在当前选用的布局内")
                config = prepare_camera(row, settings, layout)
                launch_camera(row, config, current_mvs_batch(settings) if settings else None)
        elif run:
            run.request_stop()
        return public_camera(row)


async def write_upload(request, path):
    try:
        with path.open("xb") as file:
            size = 0
            async for part in request.stream():
                size += len(part)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "图片大小上限为 24 MiB")
                file.write(part)
            if not size:
                raise HTTPException(422, "请上传图片")
    except BaseException:
        path.unlink(missing_ok=True)
        raise


@app.post("/api/references")
async def add_reference(request: Request):
    reference = uuid4().hex
    path = DATA / "references" / reference
    await write_upload(request, path)
    try:
        await asyncio.to_thread(engine_command, ["validate-reference", str(path)], 15)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return {"reference": reference}


@app.post("/api/replay")
async def replay(request: Request, black_spot: bool = True, hair: bool = True, damage: bool = False,
                 contrast: int = 20, min_area: int = 8, hair_length: int = 24,
                 damage_area: int = 80, reference: str = "", color_stain: bool = False,
                 spot_mm: float = 0, hair_mm: float = 0, damage_mm2: float = 0, delta_e: float = 5,
                 stain_area_mm2: float = 0,
                 fov_width_mm: float | None = Query(None, gt=0, le=100000),
                 fov_height_mm: float | None = Query(None, gt=0, le=100000)):
    try:
        recipe = Recipe(black_spot=black_spot, hair=hair, damage=damage, contrast=contrast,
                        min_area=min_area, hair_length=hair_length, damage_area=damage_area, reference=reference,
                        color_stain=color_stain, spot_mm=spot_mm, hair_mm=hair_mm, damage_mm2=damage_mm2,
                        delta_e=delta_e, stain_area_mm2=stain_area_mm2)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors()) from exc
    args = recipe_args(recipe)
    validate_metric(recipe, fov_width_mm, fov_height_mm)
    fov = [str(fov_width_mm or 0), str(fov_height_mm or 0)]
    if not replay_slots.acquire(blocking=False):
        raise HTTPException(429, "回放任务繁忙，请稍后重试")
    try:
        run_id = uuid4().hex
        path = DATA / "runs" / run_id
        path.mkdir()
        image = path / "input"
        try:
            await write_upload(request, image)
            result = await asyncio.to_thread(engine_command, ["replay", str(image), str(path), *args, *fov,
                                                              *physical_args(recipe), str(recipe.stain_area_mm2)], 15)
            return await asyncio.to_thread(save_result, None, "图片回放", None, recipe, run_id, result)
        finally:
            image.unlink(missing_ok=True)
            if not any(path.iterdir()):
                path.rmdir()
    finally:
        replay_slots.release()


def result_filter(camera_id, verdict):
    terms, values = [], []
    if camera_id:
        terms.append("camera_id = ?")
        values.append(camera_id)
    if verdict:
        terms.append("verdict = ?")
        values.append(verdict)
    return terms, values


@app.get("/api/results")
def results(camera_id: str = "", verdict: Literal["", "OK", "NG", "INCOMPLETE"] = "",
            before: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=100)):
    terms, values = result_filter(camera_id, verdict)
    if before:
        terms.append("id < ?")
        values.append(before)
    where = " WHERE " + " AND ".join(terms) if terms else ""
    with closing(connect_db()) as db:
        rows = db.execute(f"SELECT {RESULT_FIELDS} FROM inspections{where} ORDER BY id DESC LIMIT ?", (*values, limit))
        return [result_row(row) for row in rows]


@app.get("/api/results/page")
def result_page(camera_id: str = "", verdict: Literal["", "OK", "NG", "INCOMPLETE"] = "",
                page: int = Query(1, ge=1), limit: int = Query(30, ge=1, le=100),
                through: int | None = Query(None, ge=0)):
    terms, values = result_filter(camera_id, verdict)
    with closing(connect_db()) as db, db:
        db.execute("BEGIN")
        if through is None:
            through = db.execute("SELECT last_id FROM result_sequence WHERE id=1").fetchone()[0]
        terms.append("id <= ?")
        values.append(through)
        where = " WHERE " + " AND ".join(terms)
        total = db.execute(f"SELECT count(*) FROM inspections{where}", values).fetchone()[0]
        pages = max(1, (total + limit - 1) // limit)
        page = min(page, pages)
        rows = db.execute(f"SELECT {RESULT_FIELDS} FROM inspections{where} ORDER BY id DESC LIMIT ? OFFSET ?",
                          (*values, limit, (page - 1) * limit))
        return {"items": [result_row(row) for row in rows], "page": page, "pages": pages,
                "total": total, "through": through}


cleanup_lock = threading.Lock()


def cleanup_evidence():
    with cleanup_lock:
        after = 0
        while True:
            with closing(connect_db()) as db:
                batch = db.execute("""
                    SELECT rowid, run_id, name FROM evidence_cleanup WHERE rowid > ?
                    ORDER BY rowid LIMIT 250
                """, (after,)).fetchall()
            if not batch:
                return
            done = []
            for row in batch:
                after = row["rowid"]
                run_id, name = row["run_id"], row["name"]
                if re.fullmatch(r"[0-9a-f]{32}", run_id) and re.fullmatch(r"[0-9]+(?:-[0-9]+)?(?:-original)?\.jpg", name):
                    try:
                        (DATA / "runs" / run_id / name).unlink(missing_ok=True)
                    except OSError:
                        LOG.exception("Cannot remove evidence %s/%s", run_id, name)
                        continue
                done.append((after,))
            with closing(connect_db()) as db, db:
                db.executemany("DELETE FROM evidence_cleanup WHERE rowid=?", done)


@app.delete("/api/results")
def clear_results(background: BackgroundTasks, confirm: bool = False):
    if not confirm:
        raise HTTPException(400, "需要确认清除历史记录")
    with closing(connect_db()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""
            INSERT OR IGNORE INTO evidence_cleanup
            SELECT run_id, json_extract(result, '$.evidence') FROM inspections
            WHERE json_extract(result, '$.evidence') <> ''
        """)
        db.execute("""
            INSERT OR IGNORE INTO evidence_cleanup
            SELECT run_id, json_extract(defect.value, '$.image')
            FROM inspections, json_each(inspections.result, '$.defects') AS defect
            WHERE json_extract(defect.value, '$.image') <> ''
        """)
        db.execute("""
            INSERT OR IGNORE INTO evidence_cleanup
            SELECT run_id, json_extract(defect.value, '$.original_image')
            FROM inspections, json_each(inspections.result, '$.defects') AS defect
            WHERE json_extract(defect.value, '$.original_image') <> ''
        """)
        deleted = db.execute("DELETE FROM inspections").rowcount
    background.add_task(cleanup_evidence)
    return {"deleted": deleted}


@app.get("/api/stats")
def stats(camera_id: str = ""):
    terms, values = result_filter(camera_id, "")
    where = " WHERE " + " AND ".join(terms) if terms else ""
    counts = {"OK": 0, "NG": 0, "INCOMPLETE": 0}
    with closing(connect_db()) as db, db:
        db.execute("BEGIN")
        for row in db.execute(f"SELECT verdict, count(*) n FROM inspections{where} GROUP BY verdict", values):
            counts[row["verdict"]] = row["n"]
        defects = dict(db.execute("""
            SELECT json_extract(item.value, '$.type'), count(*)
            FROM inspections, json_each(inspections.result, '$.defects') AS item
        """ + where + " GROUP BY 1", values))
    return {"counts": counts, "defects": defects,
            "ng_rate": counts["NG"] / max(1, counts["OK"] + counts["NG"])}


@app.get("/api/results/{result_id}/image")
@app.get("/api/results/{result_id}/image/{defect_index}")
@app.get("/api/results/{result_id}/image/{defect_index}/{variant}")
def evidence(result_id: int, defect_index: int = 0, variant: Literal["marked", "original"] = "marked"):
    with closing(connect_db()) as db:
        row = db.execute("SELECT run_id, result FROM inspections WHERE id=?", (result_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "缺陷局部图不存在")
    result = json.loads(row["result"])
    if not 0 <= defect_index < len(result["defects"]):
        raise HTTPException(404, "缺陷局部图不存在")
    defect = result["defects"][defect_index]
    directory = DATA / "runs" / row["run_id"]
    original = variant == "original"
    name = defect.get("original_image" if original else "image")
    pattern = r"[0-9]+(?:-[0-9]+)?-original\.jpg" if original else r"[0-9]+-[0-9]+\.jpg"
    if name and re.fullmatch(pattern, name):
        path = directory / name
        if path.is_file():
            return FileResponse(path, media_type="image/jpeg")

    # Earlier rows only have an annotated full-frame file. Crop it when requested.
    legacy = result.get("evidence")
    if not original and legacy and re.fullmatch(r"[0-9]+\.jpg", legacy) and (directory / legacy).is_file():
        box = [str(defect[key]) for key in ("x", "y", "width", "height")]
        try:
            process = subprocess.run([str(ENGINE), "crop-evidence", str(directory / legacy), *box],
                                     capture_output=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise HTTPException(503, "历史证据图裁剪失败") from exc
        if process.returncode == 0 and process.stdout:
            return Response(process.stdout, media_type="image/jpeg")
    raise HTTPException(404, "缺陷局部图不存在")


@app.get("/api/samples/white-tissue", include_in_schema=False)
def tissue_sample():
    return FileResponse(TISSUE_SAMPLE, media_type="image/png")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "web/index.html")
