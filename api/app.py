"""Local inspection control and reporting API."""
import asyncio
from contextlib import asynccontextmanager, closing, nullcontext
from datetime import datetime, timezone
from dataclasses import dataclass, field
from ipaddress import IPv4Address
import json
import logging
import math
import os
from pathlib import Path
import re
from queue import Queue
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
from typing import Literal
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from .demo import DemoConfig, DemoThreads, mvs_color_height, plan, roll_map

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("INSPECTION_DATA", ROOT / "data")).resolve()
ENGINE = Path(os.getenv("INSPECTION_ENGINE", ROOT / "build/inspection_engine")).resolve()
MVS_VIRTUAL_CONFIG = Path("/var/tmp/VirtualCamera/VirtualCameraConfig.ini")
MVS_START_TIMEOUT_SECONDS = 20
MVS_SHUTDOWN_GRACE_SECONDS = 8
MVS_RESULT_BATCH_SIZE = 8
MVS_RESULT_BATCH_SECONDS = 0.25
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "40000000")
MAX_UPLOAD_BYTES = 24 * 1024 * 1024
LOG = logging.getLogger(__name__)
TISSUE_SAMPLE = ROOT / "samples" / "white-tissue.png"
DEFECT_TYPES = {"black_spot": "b", "hair": "h", "damage": "d", "color_stain": "s"}
PIXEL_FORMATS = Literal["Auto", "Mono8", "BayerRG8", "BayerBG8", "BayerGR8", "BayerGB8",
                        "RGB8", "BGR8", "RGB8Packed", "BGR8Packed"]


class DetectionThresholds(BaseModel):
    spot_mm: float = Field(default=0, ge=0, le=100)
    spot_kernel_radius: int = Field(default=3, ge=1, le=15)
    spot_max_aspect: float = Field(default=4, gt=1, le=100)
    spot_max_length_px: int = Field(default=21, ge=1, le=10000)
    hair_mm: float = Field(default=0, ge=0, le=10000)
    hair_kernel_radius: int = Field(default=10, ge=1, le=15)
    hair_min_aspect: float = Field(default=4, ge=1, le=100)
    hair_max_width_px: int = Field(default=12, ge=1, le=10000)
    damage_mm2: float = Field(default=0, ge=0, le=1000000)
    damage_min_gray: int = Field(default=245, ge=1, le=255)
    delta_e: float = Field(default=5, gt=0, le=200)
    stain_area_mm2: float = Field(default=0, ge=0, le=1000000)
    stain_min_chroma: float = Field(default=0.25, ge=0, le=100)
    contrast: int = Field(default=20, ge=1, le=255)
    dark_close_radius: int = Field(default=1, ge=0, le=5)
    min_area: int = Field(default=8, ge=1, le=100000)
    hair_length: int = Field(default=24, ge=2, le=10000)
    damage_area: int = Field(default=80, ge=1, le=1000000)


class Recipe(DetectionThresholds):
    reference: str = ""
    black_spot: bool = True
    hair: bool = True
    damage: bool = False
    color_stain: bool = False


class CameraEnable(BaseModel):
    enabled: bool


class LayoutGeometry(BaseModel):
    web_width_mm: float = Field(default=300, gt=0, le=100000)
    overlap_mm: float = Field(default=2, ge=0, le=1000)
    overlap_percent: float = Field(default=10, ge=0, le=75)


class CameraLayoutRow(BaseModel):
    sensor_mode: Literal["mono", "color"] = "mono"
    offset_mm: float = Field(default=0, ge=0, le=10000)
    cameras: list[str | None] = Field(default_factory=lambda: [None], min_length=1, max_length=99)


class CameraLayout(LayoutGeometry):
    name: str = Field(min_length=1, max_length=80)
    capture_groups: dict[str, int] = Field(default_factory=dict)
    rows: list[CameraLayoutRow] = Field(default_factory=lambda: [CameraLayoutRow()], min_length=1, max_length=99)

    def __init__(self, **values):
        profile = values.get("profile")
        if "rows" not in values and profile in ("three", "seven"):
            mono, color = (2, 1) if profile == "three" else (4, 3)
            cameras = values.get("cameras") or []
            if len(cameras) != mono + color:
                cameras = (cameras + [None] * (mono + color))[:mono + color]
            if profile == "seven":
                values = {"web_width_mm": 3000, "overlap_mm": 20, "overlap_percent": 0, **values}
            values["rows"] = [
                {"sensor_mode": "mono", "cameras": cameras[:mono]},
                {"sensor_mode": "color", "cameras": cameras[mono:],
                 "offset_mm": values.get("color_offset_mm", 300)},
            ]
        super().__init__(**values)

    @property
    def cameras(self):
        return [camera_id for row in self.rows for camera_id in row.cameras]


class CameraLayoutSelection(BaseModel):
    layout_id: str | None = None


class MvsWorkcellSettings(BaseModel):
    speed_m_min: float = Field(default=15, gt=0, le=300)
    area_fps_mode: Literal["camera", "custom"] = "camera"
    custom_fps: float | None = Field(default=None, ge=0.1, le=240)
    detection_backend: Literal["cpu", "gpu"] = "cpu"
    detect_threads: int = Field(default=1, ge=1, le=4)
    writer_threads: int = Field(default=1, ge=1, le=4)

    @property
    def effective_detect_threads(self):
        return 1 if self.detection_backend == "gpu" else self.detect_threads

    @property
    def speed_mm_s(self):
        return self.speed_m_min * 1000 / 60


@dataclass(frozen=True)
class MvsBatch:
    id: str
    epoch_ms: int
    settings: MvsWorkcellSettings
    paper_changes: list[tuple[int, str]] = field(default_factory=list)

    @property
    def current_roll(self):
        return self.paper_changes[-1][1] if self.paper_changes else self.id

    def tag_result(self, result, config):
        captured_at = result.pop("captured_at_ms", None)
        if captured_at is None:
            captured_at = time.monotonic_ns() // 1_000_000
        for epoch, roll_id in reversed(self.paper_changes):
            if captured_at < epoch:
                continue
            result["mvs_batch"] = roll_id
            if result.get("position_scope") in ("host_estimate", "continuous_session"):
                y = (captured_at - epoch) * self.settings.speed_mm_s / 1000 - config.position_y_mm
                result["roll_y_mm"] = y
                result["position_scope"] = "host_estimate"
                for defect in result["defects"]:
                    if "longitudinal_mm" in defect:
                        defect["longitudinal_mm"] = y + defect["center_mm"][1]
            break


class CameraConfig(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    mode: Literal["gige", "card", "virtual_line"]
    mvs_demo_slot: int | None = Field(default=None, ge=1, le=3)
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
            CREATE TABLE IF NOT EXISTS detection_thresholds (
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
            if db.execute("SELECT 1 FROM detection_thresholds WHERE id=1").fetchone() is None:
                camera = db.execute("""SELECT config FROM cameras WHERE archived=0
                                       ORDER BY enabled DESC, camera_number LIMIT 1""").fetchone()
                recipe = json.loads(camera["config"]).get("recipe", {}) if camera else {}
                thresholds = DetectionThresholds(**recipe)
                db.execute("INSERT OR IGNORE INTO detection_thresholds VALUES(1, ?)", (thresholds.json(),))
        db.execute("""CREATE INDEX IF NOT EXISTS inspection_roll
            ON inspections(json_extract(result, '$.roll_id'), id)
            WHERE camera_id LIKE 'demo-%'""")
        db.execute("""CREATE INDEX IF NOT EXISTS inspection_mvs_batch
            ON inspections(json_extract(result, '$.mvs_batch'), id)
            WHERE json_extract(result, '$.mvs_batch') IS NOT NULL""")


def detection_thresholds(db):
    row = db.execute("SELECT config FROM detection_thresholds WHERE id=1").fetchone()
    return DetectionThresholds.parse_raw(row["config"])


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


def detection_options(recipe):
    return ",".join(map(str, (recipe.spot_kernel_radius, recipe.spot_max_aspect, recipe.spot_max_length_px,
                              recipe.hair_kernel_radius, recipe.hair_min_aspect, recipe.hair_max_width_px,
                              recipe.damage_min_gray, recipe.stain_min_chroma, recipe.dark_close_radius)))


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
    return save_results(camera_id, camera_name, revision, recipe, run_id, [result])[0]


def save_results(camera_id, camera_name, revision, recipe, run_id, results):
    with result_write_lock, closing(connect_db()) as db, db:
        db.execute("UPDATE result_sequence SET last_id = last_id + ? WHERE id = 1", (len(results),))
        last_id = db.execute("SELECT last_id FROM result_sequence WHERE id = 1").fetchone()[0]
        first_id = last_id - len(results) + 1
        recipe_json = json.dumps(recipe.dict())
        db.executemany("""
            INSERT INTO inspections(id, camera_id, camera_name, created_at, verdict, run_id, revision, recipe, result)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, ((result_id, camera_id, camera_name, now(), result["verdict"], run_id, revision,
               recipe_json, json.dumps(result)) for result_id, result in enumerate(results, first_id)))
        rows = db.execute(f"SELECT {RESULT_FIELDS} FROM inspections WHERE id BETWEEN ? AND ? ORDER BY id",
                          (first_id, last_id))
        return [result_row(row) for row in rows]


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


def validate_detection_backend(settings):
    if settings.detection_backend != "gpu":
        return
    try:
        info = engine_command(["opencv-info"], 15)
    except HTTPException as exc:
        if exc.status_code == 504:
            LOG.warning("CUDA device probe exceeded 15 seconds (%s)", ENGINE)
            raise HTTPException(504, "CUDA 设备检查超时，请稍后重试启动，或切换为 CPU 模式") from exc
        raise
    if not info.get("cuda_built") or not info.get("cuda_devices"):
        raise HTTPException(422, "当前检测引擎没有可用的 OpenCV CUDA 设备，请使用 CUDA 版引擎或选择 CPU")


capture_groups_lock = threading.Lock()
capture_groups = {}


class CaptureGroup:
    def __init__(self, env, log):
        self.log_path = Path(log.name)
        self.lock = threading.Lock()
        self.sessions = {}
        self.process = subprocess.Popen([str(ENGINE), "capture-group"], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=log, env=env, text=True)
        threading.Thread(target=self.read_results, name=f"mvs-group-{self.process.pid}", daemon=True).start()

    def read_results(self):
        try:
            with self.process.stdout as output:
                for line in output:
                    route, separator, payload = line.partition("\t")
                    if not separator:
                        continue
                    with self.lock:
                        session = self.sessions.get(route)
                        if session:
                            session.deliver(payload)
        except (OSError, UnicodeError, ValueError):
            LOG.exception("Cannot read MVS group results (PID %s)", self.process.pid)
            self.process.kill()
        finally:
            with self.lock:
                for session in self.sessions.values():
                    session.finish()

    def send(self, command):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()


class GroupCapture:
    """One camera attempt in a shared engine process."""
    stdin = None

    def __init__(self, key, route, command, env, log):
        self.key, self.route, self.command, self.env, self.log = key, route, command, env, log
        self.messages = Queue()
        self.done = threading.Event()
        self.error = ""
        self.stdout = iter(self.messages.get, None)

    def __enter__(self):
        args = self.command[1:]
        if any(any(ch in arg for ch in "\x00\r\n") for arg in args):
            raise ValueError("采集参数不能包含换行或空字符")
        encoded = " ".join('"' + arg.replace("\\", "\\\\").replace('"', '\\"') + '"' for arg in args)
        with capture_groups_lock:
            group = capture_groups.get(self.key)
            if group is None or group.process.poll() is not None:
                group = capture_groups[self.key] = CaptureGroup(self.env, self.log)
            self.group = group
            try:
                with group.lock:
                    group.sessions[self.route] = self
                    group.send(f"start {self.route} {encoded}")
            except OSError:
                with group.lock:
                    group.sessions.pop(self.route, None)
                if not group.sessions:
                    self.retire()
                raise
        return self

    def retire(self):
        group = self.group
        if capture_groups.get(self.key) is not group:
            return
        try:
            group.process.stdin.close()
        except OSError:
            pass
        try:
            group.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            group.process.kill()
            group.process.wait()
        del capture_groups[self.key]

    def __exit__(self, *_):
        with capture_groups_lock:
            with self.group.lock:
                self.group.sessions.pop(self.route, None)
            if not self.group.sessions:
                self.retire()

    def diagnostics(self):
        if self.error or self.group.process.poll() is None:
            return self.error
        with self.group.log_path.open("rb") as log:
            log.seek(max(0, os.fstat(log.fileno()).st_size - 700))
            return log.read().decode(errors="replace").strip()

    def deliver(self, payload):
        if payload.startswith('{"event":"ended",'):
            self.error = json.loads(payload)["error"]
            self.finish()
        else:
            self.messages.put(payload)

    def finish(self):
        if not self.done.is_set():
            self.done.set()
            self.messages.put(None)

    def poll(self):
        return 0 if self.done.is_set() else self.group.process.poll()

    def terminate(self):
        with self.group.lock:
            if self.poll() is None:
                try:
                    self.group.send("stop " + self.route)
                except OSError:
                    pass

    def wait(self, timeout):
        if not self.done.wait(timeout):
            raise subprocess.TimeoutExpired("capture-group", timeout)

    def kill(self):
        # A hung SDK call cannot be stopped independently. Other members reconnect.
        with self.group.lock:
            if self.poll() is None:
                self.group.process.kill()

class CameraRun:
    def __init__(self, camera_id, config, revision, demo=None, mvs_batch=None, camera_number=None, capture_group=None):
        self.camera_id, self.config, self.revision = camera_id, config, revision
        self.demo = demo
        self.mvs_batch = mvs_batch
        self.capture_group = capture_group
        self.shutdown_grace_seconds = MVS_SHUTDOWN_GRACE_SECONDS if mvs_batch else 3
        self.camera_number = camera_number
        self.requested_threads = demo[1].counts() if demo else None
        self.actual_threads = None
        self.detection_backend = None
        self.actual_fps = None
        self.actual_detect_fps = None
        self.actual_output_fps = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name=f"camera-{camera_id}", daemon=True)
        self.process = None
        self.control_lock = threading.Lock()
        self.state = "connecting"
        self.error = ""
        self.access_blocked = False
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
                self.schedule_force_stop(process)

    def schedule_force_stop(self, process):
        timer = threading.Timer(self.shutdown_grace_seconds, process.kill)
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
        args = recipe_args(cfg.recipe, virtual or self.demo is not None or cfg.mvs_demo_slot is not None)
        triggered = virtual and cfg.trigger_mode == "On"
        scan = "line_" + cfg.line_clock if cfg.scan_type == "line" else "area"
        width_mm, height_mm = effective_fov(cfg)
        fov = [str(width_mm or 0), str(height_mm or 0)]
        placement = [str(cfg.position_x_mm), str(cfg.position_y_mm), str(cfg.station_row)]
        thresholds = physical_args(cfg.recipe)
        while not self.stop.is_set():
            run_id = uuid4().hex
            path = DATA / "runs" / run_id
            access_error = None
            previous_metrics = {}
            previous_sample = None
            previous_counts = None
            self.actual_fps = self.actual_detect_fps = self.actual_output_fps = None
            self.actual_threads = None
            self.detection_backend = None
            self.metrics = {}
            try:
                path.mkdir()
                mode = "virtual-gige" if cfg.mvs_demo_slot else cfg.mode
                command = ["capture", mode, cfg.serial, cfg.ip, cfg.interface, cfg.pixel_format,
                           str(path), str(cfg.fps), str(cfg.exposure_us), str(cfg.gain), *args,
                           scan, str(cfg.line_width if scan != "area" else cfg.area_width),
                           str(cfg.line_height if scan != "area" else cfg.area_height), str(cfg.line_rate), *fov, *thresholds,
                           *placement, str(int(cfg.continuous_position and cfg.scan_type == "line"))]
                if self.mvs_batch:
                    settings = self.mvs_batch.settings
                    command += list(map(str, (settings.speed_mm_s if scan == "area" else 0, self.mvs_batch.epoch_ms,
                                              settings.effective_detect_threads, settings.writer_threads)))
                if virtual:
                    command = ["virtual-line", str(cfg.line_width), str(cfg.line_height),
                               str(cfg.line_rate), cfg.trigger_mode, str(path),
                               str(TISSUE_SAMPLE), cfg.line_sample, *args, *fov, *thresholds,
                               cfg.line_view, *placement]
                if self.demo:
                    initial_threads = self.requested_threads
                    command = ["virtual-area", *self.demo_args(path), *args, *thresholds, *map(str, initial_threads), str(self.demo[1].workcell)]
                command.extend((str(cfg.recipe.stain_area_mm2), detection_options(cfg.recipe)))
                if self.demo and "sensor_mode" in self.demo[0]:
                    command.append(self.demo[0]["sensor_mode"])
                env = None
                if self.mvs_batch:
                    env = {**os.environ, "INSPECTION_OPENCV_CUDA":
                           "1" if self.mvs_batch.settings.detection_backend == "gpu" else "0"}
                with (path / "camera.log").open("w+") as log:
                    worker = (GroupCapture(self.capture_group, run_id, command, env, log) if self.capture_group else
                              subprocess.Popen([str(ENGINE), *command], stdout=subprocess.PIPE, stderr=log,
                                               stdin=subprocess.PIPE if virtual or self.demo else None,
                                               env=env, text=True))
                    with worker as process:
                        with self.control_lock:
                            self.process = process
                            if self.demo and self.requested_threads != initial_threads and not self.stop.is_set():
                                self.send_threads()
                        startup_timeout = threading.Event()
                        engine_ready = threading.Event()
                        startup_timer = None
                        if self.mvs_batch:
                            def expire_startup(process, engine_ready, startup_timeout):
                                with self.control_lock:
                                    if not engine_ready.is_set() and not self.stop.is_set() and process.poll() is None:
                                        startup_timeout.set()
                                        process.terminate()
                                        self.schedule_force_stop(process)

                            startup_timer = threading.Timer(MVS_START_TIMEOUT_SECONDS, expire_startup,
                                                            args=(process, engine_ready, startup_timeout))
                            startup_timer.daemon = True
                            startup_timer.start()
                        try:
                            if self.stop.is_set():
                                break
                            pending_results = []
                            pending_since = 0.0

                            def show_saved(saved):
                                self.db_saved += 1
                                if self.demo and saved["verdict"] == "NG" and (
                                        self.latest_ng is None or saved["frame"] >= self.latest_ng["frame"]):
                                    image = next((d["image"] for d in saved["defects"] if d.get("image")), None)
                                    if image:
                                        self.latest_ng = {"id": saved["id"], "frame": saved["frame"], "image": image}

                            def flush_results():
                                if not pending_results:
                                    return
                                saved_results = save_results(self.camera_id, cfg.name, self.revision, cfg.recipe,
                                                             run_id, pending_results)
                                pending_results.clear()
                                for saved in saved_results:
                                    show_saved(saved)

                            def record(result):
                                nonlocal pending_since
                                if self.mvs_batch or (self.demo and self.stop.is_set()):
                                    if self.mvs_batch:
                                        self.mvs_batch.tag_result(result, cfg)
                                    if not pending_results:
                                        pending_since = time.monotonic()
                                    pending_results.append(result)
                                    if self.mvs_batch and (len(pending_results) >= MVS_RESULT_BATCH_SIZE
                                                           or time.monotonic() - pending_since >= MVS_RESULT_BATCH_SECONDS):
                                        flush_results()
                                else:
                                    show_saved(save_result(self.camera_id, cfg.name, self.revision, cfg.recipe,
                                                           run_id, result))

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
                                        record({"verdict": "INCOMPLETE", "reason": "pipeline_loss",
                                                "missing_frames": sum(losses.values()),
                                                "losses": losses, "defects": [],
                                                **self.run_metadata()})
                                    previous_metrics = metrics
                                    if self.mvs_batch:
                                        flush_results()
                                    continue
                                if result.get("event") == "threads":
                                    self.actual_threads = result["counts"]
                                    continue
                                if result.get("event") == "ready":
                                    with self.control_lock:
                                        engine_ready.set()
                                        if startup_timer:
                                            startup_timer.cancel()
                                        self.state = "waiting_trigger" if triggered else "capturing"
                                        self.error = ""
                                    continue
                                if result.get("event"):
                                    continue
                                result.update(self.run_metadata())
                                record(result)
                                if self.frame is None or result["frame"] >= self.frame:
                                    self.frame = result["frame"]
                                    self.detection_backend = result.get("detection_backend")
                                self.frame_size = (result["width"], result["height"])
                                with self.control_lock:
                                    if not self.stop.is_set():
                                        self.state = "waiting_trigger" if triggered else "capturing"
                                        self.error = ""
                            flush_results()
                        finally:
                            if startup_timer:
                                startup_timer.cancel()
                            if process.poll() is None:
                                process.terminate()
                                try:
                                    process.wait(timeout=self.shutdown_grace_seconds)
                                except subprocess.TimeoutExpired:
                                    process.kill()
                            with self.control_lock:
                                self.process = None
                    log.seek(0)
                    if not self.stop.is_set():
                        detail = (process.diagnostics() if self.capture_group else log.read()[-700:].strip())
                        if self.mvs_batch:
                            access = re.search(r"^Open camera \(MVS (0x80000203|0x80000204|0x80000047)\)$",
                                               process.error if self.capture_group else detail, flags=re.MULTILINE)
                            if access:
                                access_error = (f"MVS {access[1]}：相机无法以独占模式打开。"
                                                "请检查 MVS 客户端或其他采集程序是否仍连接相机，并断开后重试。")
                        if startup_timeout.is_set():
                            raise RuntimeError("MVS 启动超时：SDK 未完成打开设备或开始采集" + (" · " + detail if detail else ""))
                        raise RuntimeError(detail or "采集进程已退出")
            except Exception as exc:
                if isinstance(exc, sqlite3.Error):
                    self.db_errors += 1
                if self.stop.is_set():
                    break
                self.access_blocked = access_error is not None
                self.state, self.error = "reconnecting", access_error or str(exc)
                try:
                    result = {"verdict": "INCOMPLETE", "reason": self.error, "defects": [], **self.run_metadata()}
                    if self.mvs_batch:
                        self.mvs_batch.tag_result(result, cfg)
                    save_result(self.camera_id, cfg.name, self.revision, cfg.recipe, run_id, result)
                except sqlite3.Error:
                    LOG.exception("Cannot persist camera error")
                self.frame = None
                if self.access_blocked:
                    break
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
        state = self.state
        if not self.thread.is_alive():
            state = "stopped"
        elif (self.demo or self.mvs_batch) and self.stop.is_set():
            state = "stopping"
        return {"state": state, "error": self.error, "access_blocked": self.access_blocked, "frame": self.frame,
                "detection_backend": self.detection_backend,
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
camera_action_lock = threading.Lock()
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


@app.get("/api/detection-thresholds")
def get_detection_thresholds():
    with closing(connect_db()) as db:
        return detection_thresholds(db)


@app.put("/api/detection-thresholds")
def save_detection_thresholds(thresholds: DetectionThresholds):
    with jobs_lock, closing(connect_db()) as db, db:
        db.execute("""INSERT INTO detection_thresholds VALUES(1, ?)
                      ON CONFLICT(id) DO UPDATE SET config=excluded.config""", (thresholds.json(),))
    return thresholds


@app.post("/api/demo/plan")
def demo_plan(settings: DemoConfig):
    if settings.workcell == 300:
        with closing(connect_db()) as db:
            geometry, _ = layout_demo_plan(db, settings)
            return geometry
    return plan(settings)


def layout_demo_plan(db, settings):
    if not settings.layout_id:
        raise HTTPException(422, "请选择 300 mm 仿真使用的相机布局")
    layout = load_layout(db, settings.layout_id)
    if layout is None:
        raise HTTPException(404, "相机布局不存在")
    rows = hardware_rows(db)
    validate_layout(CameraLayout(**layout), rows, require_complete=True)
    by_id = {row["id"]: row for row in rows}
    speed = settings.speed_m_min * 1000 / 60
    cameras, members = [], []
    for group in layout["rows"]:
        role = group["sensor_mode"]
        for camera_id in group["cameras"]:
            row = by_id[camera_id]
            config = CameraConfig.parse_raw(row["config"])
            width, height = config.area_width, config.area_height
            if config.scan_type != "area":
                raise HTTPException(422, f"{config.name} 为线阵，300 mm 面阵仿真需要面阵布局")
            if not (128 <= width <= 8192 and 128 <= height <= 4096):
                raise HTTPException(422, f"请为 {config.name} 设置仿真支持的帧宽 128–8192、帧高 128–4096")
            if not config.fov_height_mm:
                raise HTTPException(422, f"请在设备配置中填写 {config.name} 的纵向视野")
            position = layout_position(layout, camera_id)
            x = position["position_x_mm"]
            fov_width = position["fov_width_mm"]
            fov_height = config.fov_height_mm
            minimum = speed / (fov_height * (1 - layout["overlap_percent"] / 100))
            fps = config.fps or min(240, math.ceil(minimum * 10) / 10)
            spacing = speed / fps
            cameras.append(dict(number=row["camera_number"], name=config.name, row=position["station_row"],
                                sensor_mode=role, x_mm=x, right_mm=x + fov_width, fov_width_mm=fov_width,
                                fov_height_mm=fov_height, offset_mm=position["position_y_mm"],
                                width=width, height=height, pitch_um=fov_width * 1000 / width,
                                fps=fps, min_fps=minimum, stride_mm=spacing,
                                gap_mm=max(0, spacing - fov_height), meets_target=fps >= minimum,
                                line_hz=None, exposure_limit_us=0.5 * fov_height / height / speed * 1e6,
                                mb_s=width * height * fps * (3 if role == "color" else 1) / 1e6,
                                input_mb_s=0))
            members.append((row, config.copy(update=position)))
    return dict(workcell=settings.workcell, web_width_mm=layout["web_width_mm"], layout_name=layout["name"],
                speed_mm_s=speed, cameras=cameras, mb_s=sum(c["mb_s"] for c in cameras), input_mb_s=0), members


def virtual_dimension(device, axis, target):
    minimum, maximum, step = (device.get(f"{axis}_{suffix}") for suffix in ("min", "limit", "step"))
    if minimum is None or maximum is None or maximum < minimum:
        raise HTTPException(422, f"无法读取虚拟相机 {device['serial']} 的分辨率范围")
    step = max(1, step or 1)
    index = min(round((target - minimum) / step), (maximum - minimum) // step)
    return minimum + max(0, index) * step


@app.put("/api/demo/mvs-cameras")
def sync_demo_mvs(settings: DemoConfig):
    if settings.workcell != 300 or settings.profile != "three":
        raise HTTPException(422, "请选择 300 mm 仿真工位的三路预设")
    geometry = plan(settings)
    with jobs_lock, closing(connect_db()) as db, db:
        require_idle_mvs()
        devices = {d["serial"]: d for d in engine_command(["discover"], 20)
                   if d["mode"] == "gige" and d.get("mvs_virtual") and d["serial"]}
        rows = {row["id"]: CameraConfig.parse_raw(row["config"]) for row in hardware_rows(db)}
        bound = {cfg.serial: (camera_id, cfg) for camera_id, cfg in rows.items() if cfg.mode == "gige" and cfg.serial}
        slots = {cfg.mvs_demo_slot: cfg.serial for _, cfg in bound.values() if cfg.mvs_demo_slot}
        selections = {}
        for camera in reversed(geometry["cameras"]):
            slot = camera["number"]
            color = camera["row"] == 2
            candidates = [serial for serial, device in sorted(devices.items())
                          if serial not in selections.values() and
                          ((any(p != "Mono8" for p in device.get("pixel_formats", []))) if color
                           else ("Mono8" in device.get("pixel_formats", [])))]
            serial = slots.get(slot)
            if serial and serial not in candidates:
                raise HTTPException(409, f"已同步的虚拟相机 {serial} 当前不可用")
            if not serial:
                candidates = [s for s in candidates if s not in slots.values()]
                if not candidates:
                    raise HTTPException(409, "需要可用的两台 Mono8 和一台彩色 MVS 虚拟 GigE 相机")
                serial = candidates[0]
            selections[slot] = serial
        # Assign newly discovered monochrome cameras in serial order from left to right.
        if not (slots.keys() & {1, 2}):
            selections[1], selections[2] = sorted((selections[1], selections[2]))
        synced = []
        changed_scan_types = []
        thresholds = detection_thresholds(db).dict()
        for camera in geometry["cameras"]:
            slot = camera["number"]
            serial = selections[slot]
            device = devices[serial]
            mono = camera["row"] == 1
            camera_id, previous = bound.get(serial, (uuid4().hex, None))
            recipe = previous.recipe.copy(update=thresholds) if previous and previous.mvs_demo_slot else Recipe(
                black_spot=mono, hair=mono, damage=mono, color_stain=not mono, **thresholds)
            width = virtual_dimension(device, "width", camera["width"])
            target_height = camera["height"] if mono else mvs_color_height(width, settings.height)
            height = virtual_dimension(device, "height", target_height)
            height_scale = height / camera["height"] if not mono else 1
            fps = min(240, camera["fps"] / height_scale) if not mono and not settings.fps_color else camera["fps"]
            config = CameraConfig(
                name=f"MVS 虚拟面阵 · {camera['name']}", mode="gige", serial=serial, mvs_demo_slot=slot,
                area_width=width, area_height=height,
                pixel_format="Mono8" if mono else next(p for p in device["pixel_formats"] if p != "Mono8"),
                sensor_mode="mono" if mono else "color", fps=fps,
                fov_width_mm=camera["fov_width_mm"], fov_height_mm=camera["fov_height_mm"] * height_scale,
                station_row=camera["row"], position_x_mm=camera["x_mm"], position_y_mm=camera["offset_mm"],
                recipe=recipe,
            )
            validate_camera(config)
            if previous:
                if previous.scan_type != config.scan_type:
                    changed_scan_types.append(camera_id)
                db.execute("UPDATE cameras SET config=?, revision=revision+1, enabled=1 WHERE id=?",
                           (config.json(), camera_id))
            else:
                db.execute("""INSERT INTO cameras(id, config, revision, enabled, camera_number)
                              SELECT ?, ?, 1, 1, COALESCE(MAX(camera_number), 0) + 1 FROM cameras""",
                           (camera_id, config.json()))
            synced.append(public_camera(db.execute("SELECT * FROM cameras WHERE id=?", (camera_id,)).fetchone()))
        for camera_id in changed_scan_types:
            require_layout_scan_compatibility(db, camera_id, "area")
        workcell = mvs_settings(db).copy(update={key: getattr(settings, key) for key in
                                                 ("speed_m_min", "detect_threads", "writer_threads")})
        db.execute("""INSERT INTO mvs_workcell(id, config) VALUES(1, ?)
                      ON CONFLICT(id) DO UPDATE SET config=excluded.config""", (workcell.json(),))
        layout = load_layout(db)
    return {"cameras": synced, "layout": layout}


@app.post("/api/demo/start")
def demo_start(settings: DemoConfig):
    with jobs_lock, closing(connect_db()) as db:
        if any(worker.thread.is_alive() for worker in demo_workers):
            raise HTTPException(409, "请先停止当前仿真")
        thresholds = detection_thresholds(db).dict()
        if settings.workcell == 300:
            geometry, members = layout_demo_plan(db, settings)
        else:
            geometry, members = plan(settings), []
        workers = []
        epoch = time.monotonic_ns() // 1_000_000 + 2000
        roll_id = uuid4().hex
        for index, camera in enumerate(geometry["cameras"]):
            if members:
                row, config = members[index]
                config.recipe = config.recipe.copy(update=thresholds)
                recipe_args(config.recipe, virtual=True)
                validate_metric(config.recipe, *effective_fov(config))
                config.name = f"300 mm · {config.name}"
                camera["web_width_mm"] = geometry["web_width_mm"]
                camera_id, revision = f"demo-layout-{row['id']}", row["revision"]
            else:
                mono = camera["row"] == 1
                recipe = Recipe(black_spot=mono, hair=mono, damage=mono, color_stain=not mono, **thresholds)
                config = CameraConfig(name=f"{settings.workcell} mm · {camera['name']}", mode="gige",
                                      fov_width_mm=camera["fov_width_mm"], fov_height_mm=camera["fov_height_mm"],
                                      recipe=recipe)
                camera_id = f"demo-3000-{settings.profile}-{camera['number']}"
                revision = 1
            workers.append(CameraRun(camera_id, config, revision,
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
    missing_ids = set()
    with closing(connect_db()) as db:
        existing = set()
        if evidence_ids:
            placeholders = ",".join("?" for _ in evidence_ids)
            existing = {row["id"] for row in db.execute(
                f"SELECT id FROM inspections WHERE id IN ({placeholders})", evidence_ids)}
        recent = db.execute("""SELECT id, result FROM inspections
            WHERE camera_id LIKE 'demo-%' AND json_extract(result, '$.roll_id') = ?
            ORDER BY id DESC LIMIT 3000""", (roll_id,)).fetchall()
        if settings.workcell == 300 and evidence_ids:
            recent_ids = {row["id"] for row in recent}
            missing_ids = existing - recent_ids
            if missing_ids:
                placeholders = ",".join("?" for _ in missing_ids)
                recent.extend(db.execute(f"SELECT id, result FROM inspections WHERE id IN ({placeholders})",
                                         tuple(missing_ids)))
    for camera in cameras:
        candidate = camera["latest_ng"]
        if candidate and candidate["id"] not in existing:
            camera["latest_ng"] = None
    mapped = roll_map(((r["id"], json.loads(r["result"])) for r in recent), cameras,
                      balance_defects=settings.workcell == 300, evidence_only=missing_ids)
    active_workers = [w for w in workers if w.thread.is_alive()]
    return {"active": bool(active_workers), "roll_id": roll_id,
            "stopping": any(w.stop.is_set() for w in active_workers),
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
        registered = [public_camera(row) for row in db.execute("SELECT * FROM cameras WHERE archived=0")]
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
    color = config.sensor_mode == "color" or (
        config.sensor_mode == "auto" and config.pixel_format not in ("Auto", "Mono8"))
    if color and (recipe.black_spot or recipe.hair or recipe.damage):
        raise HTTPException(422, "本工位的彩色配方仅启用异色检测")
    if recipe.color_stain and config.pixel_format == "Mono8" and not virtual:
        raise HTTPException(422, "异色检测需要 Bayer 或 RGB/BGR 彩色图像")
    recipe_args(recipe, virtual or config.mvs_demo_slot is not None)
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
    config.mvs_demo_slot = None
    with jobs_lock, closing(connect_db()) as db, db:
        config.recipe = config.recipe.copy(update=detection_thresholds(db).dict())
        run = runs.get(camera_id)
        if run and run.thread.is_alive():
            raise HTTPException(409, "请先停止采集，再修改相机配置")
        records = db.execute("SELECT * FROM cameras WHERE archived=0").fetchall()
        current = next((row for row in records if row["id"] == camera_id), None)
        if current:
            previous = CameraConfig.parse_raw(current["config"])
            if (previous.mvs_demo_slot and config.mode == previous.mode and config.serial == previous.serial
                    and config.scan_type == previous.scan_type and config.sensor_mode == previous.sensor_mode):
                config.mvs_demo_slot = previous.mvs_demo_slot
        validate_camera(config)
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
            if current and config.mode != "virtual_line" and previous.scan_type != config.scan_type:
                require_layout_scan_compatibility(db, camera_id, config.scan_type)
            layout = load_layout(db)
            if layout and camera_id in layout["cameras"]:
                role = next(row["sensor_mode"] for row in layout["rows"] if camera_id in row["cameras"])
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


@app.delete("/api/cameras/{camera_id}", status_code=204)
def delete_camera(camera_id: str, revision: int):
    global mvs_batch
    with jobs_lock, closing(connect_db()) as db:
        row = db.execute("SELECT revision FROM cameras WHERE id=? AND archived=0", (camera_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "相机不存在")
        if row["revision"] != revision:
            raise HTTPException(409, "相机配置版本已更新，请刷新页面")
        run = runs.get(camera_id)
        if run and run.thread.is_alive():
            raise HTTPException(409, "请先停止采集，再删除相机")
        layouts = [layout_public(row) for row in db.execute("SELECT * FROM camera_layouts")]
        affected = [layout for layout in layouts if camera_id in layout["cameras"]]
        selected = any(layout["selected"] for layout in affected)
        if selected:
            require_idle_mvs()
        with db:
            for layout in affected:
                config = CameraLayout(**layout)
                config.capture_groups.pop(camera_id, None)
                for group in config.rows:
                    group.cameras = [None if member == camera_id else member for member in group.cameras]
                db.execute("UPDATE camera_layouts SET profile='custom', cameras=?, parameters=?, selected=0 WHERE id=?",
                           (json.dumps(config.cameras), config.json(exclude={"name"}), layout["id"]))
            db.execute("UPDATE cameras SET archived=1, enabled=0, revision=revision+1 WHERE id=?", (camera_id,))
        runs.pop(camera_id, None)
        if selected:
            mvs_batch = None
    return Response(status_code=204)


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
    return {"id": row["id"], "selected": bool(row["selected"]), "cameras": settings.cameras, **settings.dict()}


def require_idle_mvs():
    if any(run.mvs_batch and run.thread.is_alive() for run in runs.values()):
        raise HTTPException(409, "请停止所有 MVS 采集后再修改正在使用的布局")


def require_layout_scan_compatibility(db, camera_id, scan_type):
    scan_types = {row["id"]: CameraConfig.parse_raw(row["config"]).scan_type for row in hardware_rows(db)}
    for row in db.execute("SELECT * FROM camera_layouts"):
        layout = layout_public(row)
        if camera_id in layout["cameras"] and any(
            member != camera_id and member in scan_types and scan_types[member] != scan_type
            for member in layout["cameras"]
        ):
            raise HTTPException(409, f"请先解除该相机在「{layout['name']}」中的绑定，布局不能混用面阵和线阵")


def validate_layout(layout, rows, require_complete=False):
    bound = {camera for camera in layout.cameras if camera is not None}
    if any(camera not in bound or not 1 <= number <= 99 for camera, number in layout.capture_groups.items()):
        raise HTTPException(422, "采集组只支持已绑定的相机，组号须为 1 到 99")
    for number, group in enumerate(layout.rows, 1):
        if len(group.cameras) > 1 and layout.overlap_mm >= layout.web_width_mm / len(group.cameras):
            raise HTTPException(422, f"第 {number} 排的横向搭接必须小于单机名义覆盖宽度")
    roles = [group.sensor_mode for group in layout.rows for _ in group.cameras]
    cameras = {r["id"]: CameraConfig.parse_raw(r["config"]) for r in rows}
    used = set()
    scan_type = None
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
        if scan_type is not None and config.scan_type != scan_type:
            raise HTTPException(422, "同一布局只能绑定面阵或线阵相机")
        scan_type = config.scan_type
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
        parameters = config.json(exclude={"name"})
        fields = (config.name.strip(), "custom", json.dumps(config.cameras), parameters)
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


@app.delete("/api/camera-layouts/{layout_id}", status_code=204)
def delete_camera_layout(layout_id: str):
    global mvs_batch
    with jobs_lock, closing(connect_db()) as db:
        layout = load_layout(db, layout_id)
        if layout is None:
            raise HTTPException(404, "布局不存在")
        if layout["selected"]:
            require_idle_mvs()
        with db:
            db.execute("DELETE FROM camera_layouts WHERE id=?", (layout_id,))
        if layout["selected"]:
            mvs_batch = None
    return Response(status_code=204)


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
    for number, group in enumerate(layout["rows"], 1):
        if camera_id not in group["cameras"]:
            continue
        ordinal = group["cameras"].index(camera_id)
        width = layout["web_width_mm"] / len(group["cameras"])
        pad = layout["overlap_mm"] / 2
        left = max(0.0, ordinal * width - pad)
        right = min(layout["web_width_mm"], (ordinal + 1) * width + pad)
        return {"station_row": number, "position_x_mm": left, "position_y_mm": group["offset_mm"],
                "fov_width_mm": right - left}


def mvs_settings(db):
    row = db.execute("SELECT config FROM mvs_workcell WHERE id=1").fetchone()
    return MvsWorkcellSettings.parse_raw(row["config"]) if row else MvsWorkcellSettings()


def prepare_camera(row, thresholds, settings=None, layout=None):
    cfg = CameraConfig.parse_raw(row["config"])
    cfg.recipe = cfg.recipe.copy(update=thresholds.dict())
    position = layout_position(layout, row["id"])
    if position and cfg.fov_height_mm is not None:
        cfg = cfg.copy(update=position)
    if not row["enabled"]:
        raise HTTPException(409, "请先在「设备配置」启用此相机")
    if not ENGINE.is_file():
        raise HTTPException(503, "检测引擎不存在，请先编译")
    validate_camera(cfg)
    if cfg.scan_type == "area" and settings and settings.area_fps_mode == "custom":
        if settings.custom_fps is None:
            raise HTTPException(422, "请输入自定义面阵帧率")
        cfg.fps = settings.custom_fps
    return cfg


def current_mvs_batch(settings):
    global mvs_batch
    if not any(run.mvs_batch and run.thread.is_alive() for run in runs.values()):
        mvs_batch = MvsBatch(uuid4().hex, time.monotonic_ns() // 1_000_000, settings)
    return mvs_batch


def launch_camera(row, config, batch=None, layout=None):
    group = layout["capture_groups"].get(row["id"]) if layout else None
    key = (layout["id"], group) if group is not None else None
    run = CameraRun(row["id"], config, row["revision"], mvs_batch=batch, camera_number=row["camera_number"],
                    capture_group=key)
    runs[row["id"]] = run
    run.thread.start()


@app.get("/api/camera-run")
def camera_run_status():
    with jobs_lock, closing(connect_db()) as db:
        settings = mvs_settings(db)
        batch = mvs_batch
        active = any(run.mvs_batch and run.thread.is_alive() for run in runs.values())
        layout, assigned = selected_mvs_cameras(db)
        rows = [row for row in assigned if row["enabled"]]
        scan_types = sorted({json.loads(row["config"]).get("scan_type", "area")
                             for row in (assigned if layout else rows)})
        cameras = [public_camera(row) for row in rows]
        unavailable = [json.loads(row["config"])["name"] for row in assigned if not row["enabled"]]
        if layout and len(assigned) < len(layout["cameras"]):
            unavailable.append("有布局成员未配置或已改为仿真")
        for camera, row in zip(cameras, rows):
            camera["capture_group"] = layout["capture_groups"].get(row["id"]) if layout else None
            run = runs.get(row["id"])
            with run.control_lock if run else nullcontext():
                worker = run.process if run else None
                camera["capture_pid"] = (worker.group.process.pid if isinstance(worker, GroupCapture)
                                         else worker.pid if worker else None)
            camera["layout_position"] = (layout_position(layout, row["id"])
                                         if camera["fov_height_mm"] is not None else None)
        results, mapped = [], {"defects": [], "gaps": []}
        counts = {"OK": 0, "NG": 0, "INCOMPLETE": 0}
        if batch and cameras:
            # Keep this view scoped to enabled cameras in the current MVS run.
            ids = [camera["id"] for camera in cameras]
            marks = ",".join("?" for _ in ids)
            condition = f"json_extract(result, '$.mvs_batch') = ? AND camera_id IN ({marks})"
            recent = [(row["id"], json.loads(row["result"])) for row in db.execute(
                f"SELECT id, result FROM inspections WHERE {condition} ORDER BY id DESC LIMIT 3000",
                (batch.current_roll, *ids))]
            results = [result_row(row) for row in db.execute(
                f"""SELECT {RESULT_FIELDS} FROM inspections WHERE {condition} AND verdict <> 'OK'
                    ORDER BY id DESC LIMIT 30""", (batch.current_roll, *ids))]
            for _, result in recent:
                counts[result["verdict"]] += 1
            mapped = roll_map(recent,
                              [{**c, "number": c["camera_number"]} for c in cameras if c["fov_height_mm"]], merge=False)
        roll_id = batch.current_roll if batch else None
    return {"settings": settings.dict(), "active": active, "batch": roll_id,
            "cameras": cameras, "layout": layout, "unavailable": unavailable, "scan_types": scan_types,
            "results": results, "recent_counts": counts, **mapped}


@app.post("/api/camera-run/change-paper")
def change_mvs_paper(batch: str):
    global mvs_batch
    with jobs_lock:
        if mvs_batch is None or mvs_batch.current_roll != batch:
            raise HTTPException(409, "当前卷已更新，请刷新后重试")
        if any(run.mvs_batch and run.thread.is_alive() for run in runs.values()):
            mvs_batch.paper_changes.append((time.monotonic_ns() // 1_000_000, uuid4().hex))
        else:
            mvs_batch = None
        return {"batch": mvs_batch.current_roll if mvs_batch else None}


@app.put("/api/camera-run/settings")
def set_camera_run_settings(settings: MvsWorkcellSettings):
    if settings.area_fps_mode == "custom" and settings.custom_fps is None:
        raise HTTPException(422, "请输入自定义面阵帧率")
    with jobs_lock, closing(connect_db()) as db, db:
        if any(run.mvs_batch and run.thread.is_alive() for run in runs.values()):
            raise HTTPException(409, "请停止所有 MVS 相机后再修改工位参数")
        db.execute("""INSERT INTO mvs_workcell(id, config) VALUES(1, ?)
                      ON CONFLICT(id) DO UPDATE SET config=excluded.config""", (settings.json(),))
    return settings


def mvs_virtual_producer_in_use():
    for maps in Path("/proc").glob("[0-9]*/maps"):
        try:
            with maps.open(errors="replace") as entries:
                if any("libMvProducerVIR.so" in entry for entry in entries):
                    return True
        except OSError:
            continue
    return False


def check_mvs_virtual_access(pending, recover_access):
    serials = {config.serial for _, config in pending
               if config.mode == "gige" and re.fullmatch(r"Vir[0-9]+", config.serial)}
    if not serials:
        return []
    try:
        with os.fdopen(os.open(MVS_VIRTUAL_CONFIG, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
            metadata = os.fstat(source.fileno())
            if not stat.S_ISREG(metadata.st_mode):
                raise OSError("MVS virtual configuration is not a regular file")
            original = source.read()
    except FileNotFoundError:
        return []
    except OSError as exc:
        if recover_access:
            raise HTTPException(409, "无法读取 MVS 虚拟设备状态") from exc
        return []
    stale = []

    def reset_section(match):
        serial = match[1].decode("ascii")
        if serial not in serials:
            return match[0]
        section, changed = re.subn(rb"(?m)^bIsConnect=1(?=\r?$)", b"bIsConnect=0", match[0])
        if changed == 1:
            stale.append(serial)
            return section
        return match[0]

    restored = re.sub(rb"(?m)^\[(Vir[0-9]+)\]\r?\n[^\[]*", reset_section, original)
    if not stale:
        return []
    if not recover_access:
        return stale
    if any(run.mvs_batch and run.thread.is_alive() for run in runs.values()) or mvs_virtual_producer_in_use():
        raise HTTPException(409, "MVS 虚拟设备仍在使用。请停止 MVS 采集并关闭占用虚拟设备的程序后重试。")

    temporary = None
    try:
        backup = DATA / f"VirtualCameraConfig.before-recovery-{uuid4().hex}.ini"
        backup.write_bytes(original)
        with tempfile.NamedTemporaryFile(dir=MVS_VIRTUAL_CONFIG.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(restored)
            temporary_metadata = os.fstat(output.fileno())
            if (temporary_metadata.st_uid, temporary_metadata.st_gid) != (metadata.st_uid, metadata.st_gid):
                os.fchown(output.fileno(), metadata.st_uid, metadata.st_gid)
            os.fchmod(output.fileno(), stat.S_IMODE(metadata.st_mode))
        current = MVS_VIRTUAL_CONFIG.lstat()
        if (current.st_ino, current.st_dev, current.st_mtime_ns, current.st_size) != (
                metadata.st_ino, metadata.st_dev, metadata.st_mtime_ns, metadata.st_size
        ) or mvs_virtual_producer_in_use():
            raise HTTPException(409, "MVS 虚拟设备状态刚刚发生变化，请重新检查后重试")
        os.replace(temporary, MVS_VIRTUAL_CONFIG)
        LOG.info("Recovered MVS virtual connection flags for %s (backup: %s)", ", ".join(stale), backup.name)
    except OSError as exc:
        raise HTTPException(409, "无法写入 MVS 虚拟设备状态，请检查服务的文件权限") from exc
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)
    return stale


class MvsDisconnectRequest(BaseModel):
    serials: list[str] = Field(min_length=1)


@app.post("/api/camera-run/disconnect")
def disconnect_mvs_virtual_devices(request: MvsDisconnectRequest):
    serials = set(request.serials)
    if any(not re.fullmatch(r"Vir[0-9]+", serial) for serial in serials):
        raise HTTPException(422, "此操作仅支持本机 MVS 虚拟相机")
    with jobs_lock, closing(connect_db()) as db:
        _, assigned = selected_mvs_cameras(db)
        pending = []
        for row in assigned:
            config = CameraConfig.parse_raw(row["config"])
            if row["enabled"] and config.mode == "gige" and config.serial in serials:
                run = runs.get(row["id"])
                if run and run.thread.is_alive():
                    raise HTTPException(409, "请先停止目标相机采集")
                pending.append((row, config))
        if {config.serial for _, config in pending} != serials:
            raise HTTPException(409, "相机已变更，请刷新后重试")
        disconnected = check_mvs_virtual_access(pending, recover_access=True)
        for row, _ in pending:
            run = runs.get(row["id"])
            if run and run.access_blocked:
                run.access_blocked = False
                run.error = ""
        return {"disconnected": disconnected}


@app.post("/api/camera-run/{action}")
@app.post("/api/camera-run/groups/{group}/{action}")
def control_camera_run(action: Literal["start", "stop"], group: int | None = None):
    with camera_action_lock:
        result = apply_camera_run_action(action, group)
        if isinstance(result, MvsWorkcellSettings):
            validate_detection_backend(result)
            return apply_camera_run_action(action, group, gpu_checked=True)
        return result


def apply_camera_run_action(action, group, *, gpu_checked=False):
    with jobs_lock, closing(connect_db()) as db:
        layout, assigned = selected_mvs_cameras(db)
        if group is not None:
            assigned = [row for row in assigned if layout and layout["capture_groups"].get(row["id"]) == group]
            if not assigned:
                raise HTTPException(404, "当前布局没有该采集组")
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
        settings = mvs_settings(db)
        thresholds = detection_thresholds(db)
        pending = []
        for row in rows:
            run = runs.get(row["id"])
            if run and run.thread.is_alive():
                if run.stop.is_set():
                    raise HTTPException(409, "部分相机正在停止，请稍后启动")
                continue
            pending.append((row, prepare_camera(row, thresholds, settings, layout)))
        if pending and settings.detection_backend == "gpu" and not gpu_checked:
            return settings
        stale = check_mvs_virtual_access(pending, recover_access=False)
        if stale:
            return {"count": 0, "recovery_required": stale}
        if pending:
            batch = current_mvs_batch(settings)
            for row, config in pending:
                launch_camera(row, config, batch, layout)
        return {"count": len(pending)}


@app.post("/api/cameras/{camera_id}/{action}")
def control_camera(camera_id: str, action: Literal["start", "stop", "trigger"]):
    with camera_action_lock:
        result = apply_camera_action(camera_id, action)
        if isinstance(result, MvsWorkcellSettings):
            validate_detection_backend(result)
            return apply_camera_action(camera_id, action, gpu_checked=True)
        return result


def apply_camera_action(camera_id, action, *, gpu_checked=False):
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
                        settings = mvs_settings(db)
                        if layout and camera_id not in layout["cameras"]:
                            raise HTTPException(409, "此相机不在当前选用的布局内")
                        if layout:
                            validate_layout(CameraLayout(**layout), hardware_rows(db), require_complete=True)
                with closing(connect_db()) as db:
                    config = prepare_camera(row, detection_thresholds(db), settings, layout)
                if settings and settings.detection_backend == "gpu" and not gpu_checked:
                    return settings
                stale = check_mvs_virtual_access([(row, config)], recover_access=False)
                if stale:
                    return {"recovery_required": stale}
                launch_camera(row, config, current_mvs_batch(settings) if settings else None, layout)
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
                 reference: str = "", color_stain: bool = False,
                 fov_width_mm: float | None = Query(None, gt=0, le=100000),
                 fov_height_mm: float | None = Query(None, gt=0, le=100000)):
    with closing(connect_db()) as db:
        recipe = Recipe(black_spot=black_spot, hair=hair, damage=damage, reference=reference,
                        color_stain=color_stain, **detection_thresholds(db).dict())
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
                                                              *physical_args(recipe), str(recipe.stain_area_mm2),
                                                              detection_options(recipe)], 15)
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
def clear_results(background: BackgroundTasks, confirm: bool = False, scope: Literal["all", "mvs"] = "all"):
    if not confirm:
        raise HTTPException(400, "需要确认清除历史记录")
    condition = "json_extract(inspections.result, '$.mvs_batch') IS NOT NULL" if scope == "mvs" else "1"
    with closing(connect_db()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(f"""
            INSERT OR IGNORE INTO evidence_cleanup
            SELECT run_id, json_extract(result, '$.evidence') FROM inspections
            WHERE {condition} AND json_extract(result, '$.evidence') <> ''
        """)
        db.execute(f"""
            INSERT OR IGNORE INTO evidence_cleanup
            SELECT run_id, json_extract(defect.value, '$.image')
            FROM inspections, json_each(inspections.result, '$.defects') AS defect
            WHERE {condition} AND json_extract(defect.value, '$.image') <> ''
        """)
        db.execute(f"""
            INSERT OR IGNORE INTO evidence_cleanup
            SELECT run_id, json_extract(defect.value, '$.original_image')
            FROM inspections, json_each(inspections.result, '$.defects') AS defect
            WHERE {condition} AND json_extract(defect.value, '$.original_image') <> ''
        """)
        deleted = db.execute(f"DELETE FROM inspections WHERE {condition}").rowcount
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
