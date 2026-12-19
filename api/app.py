"""Local inspection control and reporting API."""
import asyncio
import fcntl
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager, closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
import hashlib
import hmac
from io import BytesIO
from ipaddress import IPv4Address
import json
from http.client import HTTPException as HttpProtocolError
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Literal
from urllib.parse import quote, unquote
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel, Field, conint, constr, field_validator
from starlette.background import BackgroundTask

from .collector_groups import current_deployment, has_group_config, migrate_layout_collectors, parse_groups, selected_layout
from .demo import DemoConfig, DemoThreads, mvs_color_height, plan, roll_map
from .service_management import service_router
from .service_metrics import SAMPLE_INTERVAL, ServiceMetrics
from .service_process import collector_artifacts, find_service
from .worker_socket import WorkerConnection, worker_socket

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("INSPECTION_DATA", ROOT / "data")).resolve()
DEFAULT_GROUP = 1
ENGINE = Path(os.getenv("INSPECTION_ENGINE", ROOT / "build/inspection_engine")).resolve()
MVS_VIRTUAL_CONFIG = Path("/var/tmp/VirtualCamera/VirtualCameraConfig.ini")
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "67108864")
MAX_UPLOAD_BYTES = 24 * 1024 * 1024
LOG = logging.getLogger(__name__)
TISSUE_SAMPLE = ROOT / "samples" / "white-tissue.png"
SAMPLE_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".pgm", ".ppm", ".pbm"}
DEFECT_TYPES = {"black_spot": "b", "hair": "h", "damage": "d", "color_stain": "s"}
TRIAL_IMAGE_STAGES = {"input", "reference", "grayscale", "blackhat", "threshold", "roi-filtered",
                      "reference-silhouette", "observed-silhouette", "silhouette-threshold",
                      "chroma-mask", "delta-e", "candidate-mask",
                      "components", "detections"}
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


class ReferenceSampleCapture(BaseModel):
    count: conint(strict=True, ge=1, le=500) = 15


class ReferenceSampleMeanRequest(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=500)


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
    switch_from: str | None = None
    expected_layout_id: str | None = None


class MvsWorkcellSettings(BaseModel):
    speed_m_min: float = Field(default=15, gt=0, le=300)
    area_fps_mode: Literal["camera", "custom"] = "camera"
    custom_fps: float | None = Field(default=None, ge=0.1, le=240)
    detection_backend: Literal["cpu", "gpu"] = "cpu"
    detect_threads: int = Field(default=1, ge=1, le=4)
    writer_threads: int = Field(default=1, ge=1, le=10)

    @property
    def effective_detect_threads(self):
        return 1 if self.detection_backend == "gpu" else self.detect_threads

    @property
    def speed_mm_s(self):
        return self.speed_m_min * 1000 / 60


class CollectorProfile(BaseModel):
    detect_threads: int = Field(default=1, ge=1, le=4)
    writer_threads: int = Field(default=1, ge=1, le=10)
    cpu_fast_blackhat: bool = True
    large_dark_mask: bool = False
    reflection_damage: bool = False
    rgb_stain: bool = False
    rgb_stain_downsample: bool = False
    fast_blackhat: bool = False
    fused_fast_blackhat: bool = False
    batch_ccl: bool = False
    batch_component_masks: bool = False
    gpu_evidence_crop: bool = False
    gpu_geometry: bool = False
    profile: bool = False
    profile_ccl: bool = False
    warmup: bool = False


class GpuCollectorProfile(CollectorProfile):
    warmup: bool = True
    skip_on_fallback: bool = False
    cpu_mono_before_upload: bool = False
    cpu_mono_parallel: bool = False
    cpu_mono_avx2: bool = False


class CameraBuffers(BaseModel):
    capture_queue: conint(strict=True, ge=1, le=64) = 4
    frame_pool: conint(strict=True, ge=1, le=64) = 8
    writer_queue: conint(strict=True, ge=1, le=64) = 4


class CameraRateSettings(BaseModel):
    area_fps_mode: Literal["camera", "custom"] = "camera"
    custom_fps: float | None = Field(default=None, ge=0.1, le=240)
    line_rate_mode: Literal["camera", "custom"] = "camera"
    custom_line_rate: int | None = Field(default=None, ge=10, le=100000)


class CollectorSettings(BaseModel):
    detection_backend: Literal["cpu", "gpu"] = "cpu"
    max_evidence_images: int = Field(default=10, ge=1, le=1000)
    save_full_frame_on_evidence_limit: bool = False
    cpu: CollectorProfile = Field(default_factory=CollectorProfile)
    gpu: GpuCollectorProfile = Field(default_factory=GpuCollectorProfile)
    camera_rates: dict[str, CameraRateSettings] | None = None
    camera_buffers: dict[str, CameraBuffers] | None = None


class ActiveCollectorProfile(CollectorProfile):
    detection_backend: Literal["cpu", "gpu"]
    skip_on_fallback: bool = False
    cpu_mono_before_upload: bool = False
    cpu_mono_parallel: bool = False
    cpu_mono_avx2: bool = False
    max_evidence_images: int = Field(default=10, ge=1, le=1000)
    save_full_frame_on_evidence_limit: bool = False
    save_ok_original: bool = False
    save_ok_images: bool = False
    speed_m_min: float
    camera_rates: dict[str, CameraRateSettings] = Field(default_factory=dict)

    @property
    def effective_detect_threads(self):
        return 1 if self.detection_backend == "gpu" else self.detect_threads

    @property
    def speed_mm_s(self):
        return self.speed_m_min * 1000 / 60


class WorkcellSpeed(BaseModel):
    speed_m_min: float = Field(gt=0, le=300)


class PaperChangeSettings(BaseModel):
    mode: Literal["manual", "automatic"] = "manual"
    length_m: Literal[15, 30, 50] = 50


class ReferenceAdaptation(BaseModel):
    width: int = Field(default=0, ge=0, le=32768)
    height: int = Field(default=0, ge=0, le=32768)
    color: Literal["auto", "mono", "color"] = "auto"


@dataclass(frozen=True)
class MvsBatch:
    id: str
    epoch_ms: int
    settings: MvsWorkcellSettings
    roll: str | None = None

    @property
    def current_roll(self):
        return self.roll or self.id

    def specification(self):
        return {"id": self.id, "epoch": self.epoch_ms, "settings": self.settings.dict()}


class CameraConfig(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    mode: Literal["gige", "card", "virtual_line"]
    mvs_demo_slot: int | None = Field(default=None, ge=1, le=8)
    simulation_source: Literal["reference", "white_tissue"] = "reference"
    simulation_sample: str = Field(default=TISSUE_SAMPLE.name, min_length=1, max_length=255)
    offset_x: int = Field(default=0, ge=0, le=32767)
    area_width: int = Field(default=0, ge=0, le=32768)
    area_height: int = Field(default=0, ge=0, le=32768)
    line_width: int = Field(default=1024, ge=128, le=16384)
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

    @field_validator("sensor_mode")
    @classmethod
    def follow_device_format(cls, value, info):
        # Older hardware configurations may still specify a manual imaging mode.
        return value if info.data.get("mode") == "virtual_line" else "auto"

    @field_validator("name", "serial", "ip", "interface", mode="before")
    @classmethod
    def trim_camera_text(cls, value):
        if isinstance(value, str):
            return value.strip()
        return value


class DefectInjectionRequest(BaseModel):
    mode: Literal["off", "automatic", "manual"]
    rate: float = Field(default=0, ge=0, le=100)
    kind: Literal["black_spot", "hair", "damage", "color_stain"] | None = None
    kinds: list[Literal["black_spot", "hair", "damage", "color_stain"]] = Field(default_factory=list, max_items=4)
    rates: tuple[float, float, float, float] | None = None
    use_detection_limits: bool = False
    session: str


MigrationId = constr(pattern=r"^[0-9a-f]{32}$")


class MigratedCamera(BaseModel):
    id: MigrationId
    camera_number: int = Field(gt=0, le=2147483647)
    enabled: bool
    config: CameraConfig


class MigratedLayout(CameraLayout):
    id: MigrationId
    selected: bool


class MigratedCollectorGroup(BaseModel):
    layout_id: MigrationId | None = None
    group_id: int = Field(ge=0, le=9)
    config: CollectorSettings


class MigratedDeployment(BaseModel):
    layout_id: MigrationId
    group_id: int = Field(ge=0, le=9)
    config: dict


class MigratedCollection(BaseModel):
    defaults: CollectorSettings | None = None
    workcell: MvsWorkcellSettings | None = None
    paper_change: PaperChangeSettings | None = None
    groups: list[MigratedCollectorGroup] = Field(default_factory=list)
    deployments: list[MigratedDeployment] = Field(default_factory=list)


MigrationSection = Literal["devices", "layouts", "collection", "detection"]


class ConfigurationMigration(BaseModel):
    format: Literal["ai-inspection-config"]
    version: Literal[1]
    devices: list[MigratedCamera] | None = None
    layouts: list[MigratedLayout] | None = None
    collection: MigratedCollection | None = None
    detection: DetectionThresholds | None = None

    class Config:
        extra = "forbid"


def connect_db(timeout=5):
    db = sqlite3.connect(DATA / "inspection.sqlite3", timeout=timeout)
    db.row_factory = sqlite3.Row
    return db


def initialize():
    for directory in (DATA, DATA / "references", DATA / "reference-samples", DATA / "runs", DATA / "trials"):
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
            CREATE TABLE IF NOT EXISTS detection_trials (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, result TEXT NOT NULL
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
            CREATE TABLE IF NOT EXISTS collector_settings (
                id INTEGER PRIMARY KEY CHECK(id=1), config TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS collector_group_settings (
                group_id INTEGER PRIMARY KEY, config TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS layout_collector_settings (
                layout_id TEXT NOT NULL, group_id INTEGER NOT NULL, config TEXT NOT NULL,
                PRIMARY KEY(layout_id, group_id)
            );
            CREATE TABLE IF NOT EXISTS layout_collector_deployments (
                layout_id TEXT NOT NULL, group_id INTEGER NOT NULL, config TEXT NOT NULL,
                PRIMARY KEY(layout_id, group_id)
            );
            CREATE TABLE IF NOT EXISTS collector_layout_migration (
                id INTEGER PRIMARY KEY CHECK(id=1), layout_id TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS mvs_workcell (
                id INTEGER PRIMARY KEY CHECK(id=1), config TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS production_rolls (
                batch TEXT NOT NULL, epoch INTEGER NOT NULL, roll TEXT NOT NULL,
                PRIMARY KEY(batch, epoch)
            );
            CREATE TABLE IF NOT EXISTS production_batch (
                id INTEGER PRIMARY KEY CHECK(id=1), config TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS paper_change_settings (
                id INTEGER PRIMARY KEY CHECK(id=1), config TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS detection_thresholds (
                id INTEGER PRIMARY KEY CHECK(id=1), config TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reference_captures (
                id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, revision INTEGER NOT NULL, layout_id TEXT
            );
            CREATE TABLE IF NOT EXISTS reference_files (
                id TEXT PRIMARY KEY, original_name TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS workbench_settings (
                id INTEGER PRIMARY KEY CHECK(id=1), visible_menus TEXT NOT NULL,
                save_original INTEGER NOT NULL DEFAULT 0,
                save_ok_images INTEGER NOT NULL DEFAULT 0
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
            workbench_columns = {row["name"] for row in db.execute("PRAGMA table_info(workbench_settings)")}
            for name in ("save_original", "save_ok_images", "show_ng_only"):
                if name not in workbench_columns:
                    db.execute(f"ALTER TABLE workbench_settings ADD COLUMN {name} INTEGER NOT NULL DEFAULT 0")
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
            migrate_layout_collectors(db, DATA, legacy_collector_settings(db).json())
        db.execute("""CREATE INDEX IF NOT EXISTS inspection_roll
            ON inspections(json_extract(result, '$.roll_id'), id)
            WHERE camera_id LIKE 'demo-%'""")
        db.execute("""CREATE INDEX IF NOT EXISTS inspection_mvs_batch
            ON inspections(json_extract(result, '$.mvs_batch'), id)
            WHERE json_extract(result, '$.mvs_batch') IS NOT NULL""")

        db.execute("""CREATE INDEX IF NOT EXISTS inspection_batch_camera_verdict
            ON inspections(json_extract(result, '$.batch_number'), camera_id, verdict)
            WHERE json_extract(result, '$.batch_number') IS NOT NULL""")
        db.execute("""CREATE INDEX IF NOT EXISTS inspection_mvs_position
            ON inspections(json_extract(result, '$.mvs_batch'), camera_id, json_extract(result, '$.roll_y_mm'))
            WHERE json_extract(result, '$.roll_y_mm') IS NOT NULL""")


def detection_thresholds(db):
    row = db.execute("SELECT config FROM detection_thresholds WHERE id=1").fetchone()
    return DetectionThresholds.parse_raw(row["config"])


def recipe_args(recipe, virtual=False, *, use_reference=False, simulate_from_reference=False):
    enabled = "".join(code for name, code in DEFECT_TYPES.items() if getattr(recipe, name))
    if not enabled:
        raise HTTPException(422, "至少启用一种缺陷检测")
    reference = ""
    if simulate_from_reference and not recipe.reference:
        raise HTTPException(422, "MVS 虚拟相机需要先保存良品参考图，再启动模拟检测")
    if (recipe.color_stain and (recipe.reference or not virtual)
            or (use_reference or simulate_from_reference) and recipe.reference):
        if not re.fullmatch(r"[0-9a-f]{32}", recipe.reference):
            raise HTTPException(422, "异色检测或参考图仿真需要有效的良品参考图")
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
    if result.get("full_frame_image"):
        result["full_frame_image"] = f"/api/results/{row['id']}/full-frame-image"
    if result.get("ng_original_image"):
        result["ng_original_image"] = f"/api/results/{row['id']}/ng-original"
    if result.get("ok_original_image"):
        result["ok_original_image"] = f"/api/results/{row['id']}/ok-original"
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


def collector_rpc(action, timeout=4, *, group=None, deployment=None, **fields):
    layout, _, _, groups = deployment or current_deployment(DATA)
    group = next(iter(groups), DEFAULT_GROUP) if group is None else group
    if group not in groups:
        raise HTTPException(422, f"当前布局未部署采集组 {group}")
    connection = WorkerConnection(worker_socket(DATA, group, layout), timeout=timeout)
    try:
        connection.request("POST", "/rpc", json.dumps({"action": action, **fields}),
                           headers={"Content-Type": "application/json"})
        with connection.getresponse() as response:
            result = json.load(response)
            if response.status != 200:
                raise HTTPException(response.status, result.get("detail", "采集服务请求失败"))
            return result
    except TimeoutError as exc:
        raise HTTPException(504, f"采集组 {group} 响应超时") from exc
    except (OSError, ValueError, HttpProtocolError) as exc:
        raise HTTPException(503, f"采集组 {group} 不可用，请查看服务管理中的组进程状态") from exc
    finally:
        connection.close()


def require_group(group):
    if group not in current_deployment(DATA)[3]:
        raise HTTPException(422, f"部署配置中没有采集组 {group}")


def camera_group(camera_id, layout, config):
    layout_id, _, _, groups = current_deployment(DATA)
    group = (layout or {}).get("capture_groups", {}).get(camera_id)
    if group is None and layout_id and config.mode != "virtual_line":
        raise HTTPException(422, f"请在相机布局中指定「{config.name}」的采集组")
    group = next(iter(groups), DEFAULT_GROUP) if group is None else group
    require_group(group)
    if config.mode == "card" and (layout_id or has_group_config(DATA)) and config.interface not in groups[group].interfaces:
        raise HTTPException(422, f"采集卡接口 {config.interface} 未分配给采集组 {group}")
    return group


def engine_command(args, timeout, group=None, **fields):
    if group is not None:
        return collector_rpc("command", timeout, group=group, args=args, **fields)
    # Discovery and image utilities can run on any reachable collector.
    candidates = sorted(current_deployment(DATA)[3], key=lambda number: group_errors.get(number, "") != "")
    if not candidates:
        raise HTTPException(503, "当前布局没有已部署的采集进程")
    for number in candidates:
        try:
            return collector_rpc("command", timeout, group=number, args=args, **fields)
        except HTTPException as exc:
            if exc.status_code != 503 or number == candidates[-1]:
                raise


def local_engine_command(args, timeout, operation="设备枚举"):
    """Run a device command in a short-lived local engine, independent of collectors."""
    if not ENGINE.is_file():
        raise HTTPException(503, "检测引擎不存在，请先编译")
    try:
        process = subprocess.run([str(ENGINE), *args], cwd=ROOT, timeout=timeout,
                                 stdin=subprocess.DEVNULL, capture_output=True, text=True)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, f"{operation}超时") from exc
    except OSError as exc:
        raise HTTPException(503, "无法启动本机检测引擎") from exc
    if process.returncode:
        diagnostic = process.stderr.strip().splitlines()
        raise HTTPException(503, diagnostic[-1] if diagnostic else f"{operation}失败")
    try:
        return json.loads(process.stdout)
    except ValueError as exc:
        raise HTTPException(502, f"{operation}结果格式无效") from exc


def validate_detection_backend(settings, group):
    if settings.detection_backend != "gpu":
        return
    try:
        info = engine_command(["opencv-info"], 15, group)
    except HTTPException as exc:
        if exc.status_code == 504:
            LOG.warning("CUDA device probe exceeded 15 seconds (%s)", ENGINE)
            raise HTTPException(504, "CUDA 设备检查超时，请稍后重试启动，或切换为 CPU 模式") from exc
        raise
    if not info.get("cuda_built") or not info.get("cuda_devices"):
        raise HTTPException(422, "当前检测引擎没有可用的 OpenCV CUDA 设备，请使用 CUDA 版引擎或选择 CPU")


def uses_sample_image(config):
    if config.mode == "virtual_line":
        # Existing line simulations without an uploaded base use the bundled sample.
        return config.simulation_source == "white_tissue" or not config.recipe.reference
    return bool(config.mode == "gige" and config.simulation_source == "white_tissue"
                and (config.mvs_demo_slot or re.fullmatch(r"Vir[0-9]+", config.serial)))


def is_simulation_sample(path):
    return path.suffix.lower() in SAMPLE_IMAGE_SUFFIXES and not path.is_symlink() and path.is_file()


def validate_simulation_sample(filename):
    if filename != Path(filename).name or not is_simulation_sample(TISSUE_SAMPLE.parent / filename):
        raise HTTPException(422, "所选模拟样例图片不存在或格式不受支持")


def hardware_capture_args(config, recipe_options, *, reference_only=False):
    scan = "line_" + config.line_clock if config.scan_type == "line" else "area"
    area = scan == "area"
    mode = "virtual-gige" if config.mvs_demo_slot else config.mode
    if not reference_only and uses_sample_image(config):
        mode = "virtual-gige-sample"
        validate_simulation_sample(config.simulation_sample)
        recipe_options = [*recipe_options[:-1], config.simulation_sample]
    fov = [str(value or 0) for value in effective_fov(config)]
    placement = list(map(str, (config.position_x_mm, config.position_y_mm, config.station_row)))
    return ["capture", mode, config.serial, config.ip, config.interface, config.pixel_format, "",
            str(config.fps), str(config.exposure_us), str(config.gain), *recipe_options, scan,
            str(config.area_width if area else config.line_width),
            str(config.area_height if area else config.line_height), str(config.line_rate), *fov,
            *physical_args(config.recipe), *placement, str(int(config.continuous_position and not area))]


class CameraRun:
    """Web-side view of a C++ job. It owns no worker or subprocess."""

    def __init__(self, camera_id, config, revision, demo=None, mvs_batch=None, camera_number=None, group=DEFAULT_GROUP,
                 collection=None, buffers=None):
        self.camera_id, self.config, self.revision = camera_id, config, revision
        self.group = group
        self.collection = collection
        self.buffers = buffers
        self.demo, self.mvs_batch, self.camera_number = demo, mvs_batch, camera_number
        self.state = {}
        self.active = self.stopping = False
        self.pid = self.session = None
        self.requested_threads = demo[1].counts() if demo else None

    def is_active(self):
        return self.active

    def is_stopping(self):
        return self.stopping

    @property
    def latest_ng(self):
        return self.state.get("latest_ng")

    @property
    def access_blocked(self):
        return self.state.get("access_blocked", False)

    def update(self, snapshot):
        self.state = snapshot["public"]
        self.active, self.stopping = snapshot["active"], snapshot["stopping"]
        self.pid, self.session = snapshot["pid"], snapshot["session"]
        self.requested_threads = snapshot.get("requested_threads", self.requested_threads)

    def specification(self):
        cfg = self.config
        virtual = cfg.mode == "virtual_line"
        sample = uses_sample_image(cfg) and not self.demo
        active_recipe = cfg.recipe.copy(update={"reference": ""}) if sample else cfg.recipe
        args = recipe_args(active_recipe, virtual or bool(self.demo) or sample,
                           use_reference=not self.demo and not sample,
                           simulate_from_reference=bool(cfg.mvs_demo_slot and cfg.scan_type == "area" and not sample))
        if not self.demo and not virtual and self.camera_number and not (
                cfg.mode == "gige" and (cfg.mvs_demo_slot or re.fullmatch(r"Vir[0-9]+", cfg.serial))):
            current = reference_sample_directory(self.camera_number) / "mean/current.png"
            if current.is_file():
                args[-1] = str(current)
        scan = "line_" + cfg.line_clock if cfg.scan_type == "line" else "area"
        fov = [str(value or 0) for value in effective_fov(cfg)]
        placement = list(map(str, (cfg.position_x_mm, cfg.position_y_mm, cfg.station_row)))
        thresholds = physical_args(cfg.recipe)
        demo_spec = None
        if self.demo:
            camera, settings, epoch, roll_id = self.demo
            geometry = (camera["width"], camera["height"], camera["fps"], settings.speed_m_min * 1000 / 60,
                        epoch, camera["fov_width_mm"], camera["fov_height_mm"], camera["x_mm"],
                        camera["offset_mm"], camera["row"], settings.detect_delay_ms,
                        settings.write_delay_ms, settings.drop_every)
            command = ["virtual-area", "", str(TISSUE_SAMPLE), *map(str, geometry), *args, *thresholds,
                       *map(str, self.requested_threads), str(settings.workcell)]
            path_index = 1
            demo_spec = {"camera": camera, "settings": settings.dict(), "epoch": epoch, "roll": roll_id}
        elif virtual:
            asset = TISSUE_SAMPLE
            if sample and cfg.simulation_source == "white_tissue":
                validate_simulation_sample(cfg.simulation_sample)
                asset = TISSUE_SAMPLE.parent / cfg.simulation_sample
            command = ["virtual-line", str(cfg.line_width), str(cfg.line_height), str(cfg.line_rate),
                       cfg.trigger_mode, "", str(asset), cfg.line_sample, *args, *fov, *thresholds,
                       cfg.line_view, *placement]
            path_index = 5
        else:
            command = hardware_capture_args(cfg, args)
            path_index = 6
            if self.mvs_batch:
                settings = self.collection or self.mvs_batch.settings
                speed_mm_s = settings.speed_mm_s if scan == "area" else (line_transport_speed(cfg) or 0) * 1000 / 60
                command += list(map(str, (speed_mm_s, self.mvs_batch.epoch_ms,
                                          settings.effective_detect_threads, settings.writer_threads)))
        command.extend((str(cfg.recipe.stain_area_mm2), detection_options(cfg.recipe)))
        if command[0] == "capture":
            command.append(f"--offset-x={cfg.offset_x}")
        if self.demo and "sensor_mode" in self.demo[0]:
            command.append(self.demo[0]["sensor_mode"])
        job = {"id": self.camera_id, "name": cfg.name, "revision": self.revision, "config": cfg.dict(),
               "recipe": active_recipe.dict(), "args": command, "path_index": path_index,
               "demo": demo_spec, "requested_threads": self.requested_threads,
               "camera_number": self.camera_number, "offset_mm": cfg.position_y_mm,
               "batch": self.mvs_batch.specification() if self.mvs_batch else None,
               "transport_speed_m_min": line_transport_speed(cfg) if cfg.scan_type == "line" else
               (self.collection or self.mvs_batch.settings).speed_m_min if self.mvs_batch else None,
               "cuda": int(self.mvs_batch.settings.detection_backend == "gpu") if self.mvs_batch else -1,
               "trigger": virtual and cfg.trigger_mode == "On"}
        if sample:
            job["recipe"]["simulation_sample"] = asset.name if virtual else cfg.simulation_sample
        layout_id = current_deployment(DATA)[0]
        if layout_id:
            job["layout_id"] = layout_id
        if self.buffers is not None:
            job["pipeline_limits"] = self.buffers.dict()
        if self.collection is not None:
            job["cuda"] = int(self.collection.detection_backend == "gpu")
            job["detection_options"] = {
                name: getattr(self.collection, name) for name in (
                    "cpu_fast_blackhat", "large_dark_mask", "reflection_damage", "rgb_stain", "rgb_stain_downsample", "fast_blackhat", "fused_fast_blackhat", "batch_ccl", "batch_component_masks",
                    "gpu_evidence_crop", "gpu_geometry", "cpu_mono_before_upload",
                    "cpu_mono_parallel", "cpu_mono_avx2", "profile", "profile_ccl", "warmup", "max_evidence_images",
                    "save_full_frame_on_evidence_limit", "skip_on_fallback", "save_ok_original", "save_ok_images")
            }
            job["collection_settings"] = self.collection.dict()
        return job

    def start(self):
        self.update(collector_rpc("start", group=self.group, job=self.specification()))

    def request_stop(self):
        if self.active:
            snapshot = collector_rpc("stop", group=self.group, id=self.camera_id)
            if snapshot:
                self.update(snapshot)
            else:
                self.active = self.stopping = False

    def trigger(self):
        self.update(collector_rpc("trigger", group=self.group, id=self.camera_id))

    def change_threads(self, requested):
        self.update(collector_rpc("threads", group=self.group, id=self.camera_id, counts=requested))

    def public(self):
        return {**self.state, "command_fps": self.config.fps, "command_line_rate": self.config.line_rate,
                "session": self.session, "collector_group": self.group}


runs = {}
mvs_batch = None
group_errors = {}
group_pids = {}
group_supports_job_options = {}
group_supports_pipeline_limits = {}
group_supports_warmup_options = {}
group_supports_save_ok_original = {}
demo_workers = []
jobs_lock = threading.Lock()
replay_slots = threading.BoundedSemaphore(2)


@contextmanager
def camera_action_lock():
    directory = worker_socket(DATA).parent
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "camera-actions.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        refresh_engine_state()
        yield


def batch_from_snapshot(spec, roll=None):
    return MvsBatch(spec["id"], spec["epoch"], MvsWorkcellSettings(**spec["settings"]), roll) if spec else None


def read_paper_change_settings(db):
    row = db.execute("SELECT config FROM paper_change_settings WHERE id=1").fetchone()
    return PaperChangeSettings.parse_raw(row["config"]) if row else PaperChangeSettings()


def advance_automatic_paper(db, batch, active, settings):
    global mvs_batch
    if not active or settings.mode != "automatic" or batch is None:
        return batch
    latest = db.execute("SELECT epoch FROM production_rolls WHERE batch=? ORDER BY epoch DESC LIMIT 1",
                        (batch.id,)).fetchone()
    if latest is None:
        return batch
    duration_ms = round(settings.length_m * 60000 / batch.settings.speed_m_min)
    now_ms = time.monotonic_ns() // 1_000_000
    boundary = latest["epoch"] + duration_ms
    if boundary > now_ms:
        return batch
    with db:
        while boundary <= now_ms:
            roll = uuid4().hex
            db.execute("INSERT OR IGNORE INTO production_rolls VALUES (?, ?, ?)", (batch.id, boundary, roll))
            boundary += duration_ms
    updated = read_production_batch(db)
    mvs_batch = updated
    return updated


def read_production_batch(db):
    row = db.execute("SELECT config FROM production_batch WHERE id=1").fetchone()
    if not row:
        return None
    config = json.loads(row["config"])
    latest = db.execute("SELECT roll FROM production_rolls WHERE batch=? ORDER BY epoch DESC LIMIT 1",
                        (config["id"],)).fetchone()
    return batch_from_snapshot(config, latest["roll"] if latest else None)


def read_group_status(group, deployment=None):
    try:
        return collector_rpc("status", 0.8, group=group, deployment=deployment), ""
    except HTTPException as exc:
        return None, exc.detail


def refresh_engine_state():
    global mvs_batch
    with jobs_lock, ThreadPoolExecutor(max_workers=16) as executor:
        deployment = current_deployment(DATA)
        groups = deployment[3]
        snapshots = list(executor.map(lambda group: read_group_status(group, deployment), groups))
        with closing(connect_db()) as db:
            mvs_batch = read_production_batch(db)
        current, demos = {}, []
        group_errors.clear()
        group_pids.clear()
        group_supports_job_options.clear()
        group_supports_pipeline_limits.clear()
        group_supports_warmup_options.clear()
        group_supports_save_ok_original.clear()
        for group, (state, error) in zip(groups, snapshots):
            group_errors[group] = error
            group_pids[group] = state.get("pid") if state else None
            group_supports_job_options[group] = bool(state and state.get("job_detection_options"))
            group_supports_pipeline_limits[group] = bool(state and state.get("job_pipeline_limits"))
            group_supports_warmup_options[group] = bool(state and state.get("job_warmup_options"))
            group_supports_save_ok_original[group] = bool(state and state.get("job_save_ok_original"))
            if not state:
                continue
            for job in state["jobs"]:
                snapshot = job.get("demo")
                demo = ((snapshot["camera"], DemoConfig(**snapshot["settings"]), snapshot["epoch"], snapshot["roll"])
                        if snapshot else None)
                worker = CameraRun(job["id"], CameraConfig(**job["config"]), job["revision"], demo,
                                   batch_from_snapshot(job.get("batch")), job.get("camera_number"), group)
                worker.update(job)
                if demo:
                    demos.append(worker)
                else:
                    current[job["id"]] = worker
        runs.clear()
        runs.update(current)
        demo_workers[:] = demos


def require_online(groups):
    for group in groups:
        require_group(group)
        if error := group_errors.get(group):
            raise HTTPException(503, error)


def reset_mvs_batch(db):
    global mvs_batch
    db.execute("DELETE FROM production_batch WHERE id=1")
    mvs_batch = None


service_metrics = ServiceMetrics(ROOT, DATA)


async def sample_service_metrics():
    while True:
        try:
            await asyncio.to_thread(service_metrics.sample)
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            LOG.exception("Cannot sample service resources")
        await asyncio.sleep(SAMPLE_INTERVAL)


def update_automatic_paper():
    with jobs_lock, closing(connect_db()) as db:
        settings = read_paper_change_settings(db)
        if settings.mode == "automatic":
            advance_automatic_paper(
                db, mvs_batch, any(run.mvs_batch and run.is_active() for run in runs.values()), settings)


async def monitor_automatic_paper():
    while True:
        try:
            await asyncio.to_thread(update_automatic_paper)
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            LOG.exception("Cannot advance automatic paper roll")
        await asyncio.sleep(0.5)


@asynccontextmanager
async def lifespan(app):
    initialize()
    service_metrics.initialize()
    sampling = asyncio.create_task(sample_service_metrics())
    paper_monitor = asyncio.create_task(monitor_automatic_paper())
    app.state.result_cleanup = None
    app.state.result_cleanup_task = None
    stop_cleanup = app.state.stop_cleanup = threading.Event()
    cleanup = asyncio.create_task(asyncio.to_thread(cleanup_evidence, stop_cleanup))
    try:
        yield
    finally:
        stop_cleanup.set()
        sampling.cancel()
        paper_monitor.cancel()
        await asyncio.gather(sampling, paper_monitor, return_exceptions=True)
        await cleanup
        if app.state.result_cleanup_task is not None:
            await app.state.result_cleanup_task


app = FastAPI(title="ai-inspection", lifespan=lifespan)
app.include_router(service_router(ROOT, DATA, read_group_status, service_metrics,
                                  lambda: local_engine_command(["interfaces"], 20)))


@app.middleware("http")
async def collector_state(request: Request, call_next):
    path = request.url.path
    if request.method == "GET" and path in ("/api/camera-layouts", "/api/collector-settings"):
        response = await call_next(request)
        if path == "/api/collector-settings":
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return response
    prefixes = ("/api/cameras", "/api/camera-run", "/api/camera-layout", "/api/demo", "/api/collector-settings")
    if path.startswith(prefixes) and path != "/api/demo/plan":
        try:
            await asyncio.to_thread(refresh_engine_state)
        except HTTPException as exc:
            if request.method != "GET" or path != "/api/cameras":
                from fastapi.responses import JSONResponse
                return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
    return await call_next(request)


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


@app.get("/api/data-migration/export")
def export_configuration(section: MigrationSection | Literal["all"] = "all"):
    snapshot = {"format": "ai-inspection-config", "version": 1}
    with closing(connect_db()) as db:
        db.execute("BEGIN")
        if section in ("all", "devices"):
            snapshot["devices"] = [
                {"id": row["id"], "camera_number": row["camera_number"], "enabled": bool(row["enabled"]),
                 "config": json.loads(row["config"])}
                for row in db.execute("SELECT * FROM cameras WHERE archived=0 ORDER BY camera_number")]
        if section in ("all", "layouts"):
            snapshot["layouts"] = [layout_public(row) for row in db.execute(
                "SELECT * FROM camera_layouts ORDER BY name, id")]
        if section in ("all", "collection"):
            groups = [{"layout_id": row["layout_id"], "group_id": row["group_id"],
                       "config": json.loads(row["config"])}
                      for row in db.execute("""
                          SELECT NULL AS layout_id, group_id, config FROM collector_group_settings
                          UNION ALL SELECT layout_id, group_id, config FROM layout_collector_settings
                          WHERE layout_id IN (SELECT id FROM camera_layouts)
                          ORDER BY layout_id, group_id""")]
            defaults = db.execute("SELECT config FROM collector_settings WHERE id=1").fetchone()
            layout_groups = {row["id"]: set(layout_public(row)["capture_groups"].values())
                             for row in db.execute("SELECT * FROM camera_layouts")}
            snapshot["collection"] = {
                "defaults": json.loads(defaults["config"]) if defaults else legacy_collector_settings(db),
                "workcell": legacy_mvs_settings(db),
                "paper_change": read_paper_change_settings(db),
                "groups": groups,
                "deployments": [{"layout_id": row["layout_id"], "group_id": row["group_id"],
                                 "config": json.loads(row["config"])}
                                for row in db.execute("SELECT * FROM layout_collector_deployments ORDER BY layout_id, group_id")
                                if row["group_id"] in layout_groups.get(row["layout_id"], ())],
            }
        if section in ("all", "detection"):
            snapshot["detection"] = detection_thresholds(db)
    return snapshot


def import_migration_devices(db, devices):
    warnings = []
    ids = {device.id for device in devices}
    if len(ids) != len(devices):
        raise HTTPException(422, "设备配置存在重复 ID")
    bindings = [CameraConfig.parse_raw(row["config"]) for row in db.execute(
        "SELECT id, config FROM cameras WHERE archived=0") if row["id"] not in ids]
    for device in devices:
        config = device.config
        validate_camera(config, check_reference=False)
        if config.recipe.reference:
            reference = config.recipe.reference
            if not re.fullmatch(r"[0-9a-f]{32}", reference):
                raise HTTPException(422, f"「{config.name}」的参考图 ID 无效")
            if not (DATA / "references" / reference).is_file():
                warnings.append(f"「{config.name}」的参考图未随配置迁移，请重新绑定参考图。")
        for other in bindings:
            if config.mode != other.mode or config.mode == "virtual_line":
                continue
            same_serial = config.serial and config.serial == other.serial
            same_ip = config.ip and config.ip == other.ip
            same_binding = ((same_serial or same_ip) if config.mode == "gige"
                            else (same_serial and config.interface == other.interface))
            if same_binding:
                raise HTTPException(409, f"「{config.name}」与「{other.name}」的设备绑定冲突")
        bindings.append(config)
        old = db.execute("SELECT camera_number FROM cameras WHERE id=?", (device.id,)).fetchone()
        number = old["camera_number"] if old else device.camera_number
        if not old and db.execute("SELECT 1 FROM cameras WHERE camera_number=?", (number,)).fetchone():
            number = db.execute("SELECT COALESCE(MAX(camera_number), 0) + 1 FROM cameras").fetchone()[0]
            warnings.append(f"「{config.name}」的相机编号已调整为 {number}。")
        db.execute("""INSERT INTO cameras(id, config, revision, camera_number, enabled, archived)
                      VALUES (?, ?, 1, ?, ?, 0)
                      ON CONFLICT(id) DO UPDATE SET config=excluded.config, enabled=excluded.enabled,
                      revision=cameras.revision+1, archived=0""",
                   (device.id, config.json(), number, device.enabled))
    return warnings


def import_migration_layouts(db, layouts):
    if len({layout.id for layout in layouts}) != len(layouts) or sum(layout.selected for layout in layouts) > 1:
        raise HTTPException(422, "布局 ID 重复，或文件选中了多个布局")
    if any(layout.selected for layout in layouts):
        db.execute("UPDATE camera_layouts SET selected=0 WHERE selected=1")
    for layout in layouts:
        existing = db.execute("SELECT selected FROM camera_layouts WHERE id=?", (layout.id,)).fetchone()
        keep_selected = bool(existing and existing["selected"])
        db.execute("""INSERT INTO camera_layouts(id, name, profile, cameras, selected, parameters)
                      VALUES (?, ?, ?, ?, ?, ?)
                      ON CONFLICT(id) DO UPDATE SET name=excluded.name, profile=excluded.profile,
                      cameras=excluded.cameras, selected=excluded.selected, parameters=excluded.parameters""",
                   (layout.id, layout.name, layout.profile, json.dumps(layout.cameras), layout.selected or keep_selected,
                    layout.json(exclude={"id", "selected", "name", "profile"})))
    for layout in layouts:
        validate_group_ownership(db, layout, layout.id)


def import_migration_collection(db, collection):
    for table, config in (("collector_settings", collection.defaults), ("mvs_workcell", collection.workcell),
                          ("paper_change_settings", collection.paper_change)):
        if config is not None:
            db.execute(f"INSERT OR REPLACE INTO {table}(id, config) VALUES(1, ?)", (config.json(),))
    available = {row["id"]: set(layout_public(row)["capture_groups"].values())
                 for row in db.execute("SELECT * FROM camera_layouts")}
    for group in collection.groups:
        if group.layout_id is None:
            db.execute("INSERT OR REPLACE INTO collector_group_settings VALUES(?, ?)",
                       (group.group_id, group.config.json()))
        else:
            if group.layout_id not in available:
                raise HTTPException(422, "采集配置引用了不存在的布局，请先导入相机布局")
            db.execute("INSERT OR REPLACE INTO layout_collector_settings VALUES(?, ?, ?)",
                       (group.layout_id, group.group_id, group.config.json()))
    for deployment in collection.deployments:
        if deployment.group_id not in available.get(deployment.layout_id, ()):
            raise HTTPException(422, "采集组部署引用了不存在的布局或采集组，请先导入对应布局")
        db.execute("INSERT OR REPLACE INTO layout_collector_deployments VALUES(?, ?, ?)",
                   (deployment.layout_id, deployment.group_id, json.dumps(deployment.config)))
    for layout_id in {item.layout_id for item in collection.deployments}:
        try:
            parse_groups({str(row["group_id"]): json.loads(row["config"]) for row in db.execute(
                "SELECT group_id, config FROM layout_collector_deployments WHERE layout_id=?", (layout_id,))
                if row["group_id"] in available[layout_id]})
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


@app.post("/api/data-migration/import")
def import_configuration(snapshot: ConfigurationMigration):
    sections = [key for key in ("devices", "layouts", "collection", "detection") if getattr(snapshot, key) is not None]
    if not sections:
        raise HTTPException(422, "导入文件未包含可迁移配置")
    with camera_action_lock(), jobs_lock, collector_control_lock(), closing(connect_db()) as db, db:
        if any(key in sections for key in ("devices", "layouts", "collection")):
            require_collectors_stopped()
        warnings = import_migration_devices(db, snapshot.devices) if snapshot.devices is not None else []
        if snapshot.layouts is not None:
            import_migration_layouts(db, snapshot.layouts)
        if snapshot.devices is not None or snapshot.layouts is not None:
            rows = layout_camera_rows(db)
            for row in db.execute("SELECT * FROM camera_layouts"):
                layout = layout_public(row)
                validate_layout(CameraLayout(**layout), rows, require_complete=layout["selected"])
        if snapshot.collection is not None:
            import_migration_collection(db, snapshot.collection)
            if snapshot.collection.deployments:
                db.execute("INSERT OR IGNORE INTO collector_layout_migration VALUES(1, ?)",
                           (snapshot.collection.deployments[0].layout_id,))
        if snapshot.detection is not None:
            db.execute("INSERT OR REPLACE INTO detection_thresholds VALUES(1, ?)", (snapshot.detection.json(),))
        if snapshot.devices is not None or snapshot.layouts is not None:
            reset_mvs_batch(db)
    return {"sections": sections, "warnings": warnings}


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
        for camera_id in group["cameras"]:
            row = by_id[camera_id]
            config = CameraConfig.parse_raw(row["config"])
            # The legacy row mode is only a fallback for an unspecified device format.
            if config.pixel_format == "Auto":
                role = "color" if config.recipe.color_stain else group["sensor_mode"]
            else:
                role = "mono" if config.pixel_format == "Mono8" else "color"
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
                simulation_source=previous.simulation_source if previous else "reference",
                simulation_sample=previous.simulation_sample if previous else TISSUE_SAMPLE.name,
                area_width=width, area_height=height,
                pixel_format="Mono8" if mono else next(p for p in device["pixel_formats"] if p != "Mono8"),
                fps=fps,
                fov_width_mm=camera["fov_width_mm"], fov_height_mm=camera["fov_height_mm"] * height_scale,
                station_row=camera["row"], position_x_mm=camera["x_mm"], position_y_mm=camera["offset_mm"],
                recipe=recipe,
            )
            validate_camera(config, check_reference=bool(config.recipe.reference))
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
        workcell = legacy_mvs_settings(db).copy(update={key: getattr(settings, key) for key in
                                                 ("speed_m_min", "detect_threads", "writer_threads")})
        db.execute("""INSERT INTO mvs_workcell(id, config) VALUES(1, ?)
                      ON CONFLICT(id) DO UPDATE SET config=excluded.config""", (workcell.json(),))
        layout = load_layout(db)
    return {"cameras": synced, "layout": layout}


@app.post("/api/demo/start")
def demo_start(settings: DemoConfig):
    with jobs_lock, closing(connect_db()) as db:
        if any(worker.is_active() for worker in demo_workers):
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
                worker.start()
        except (RuntimeError, HTTPException):
            for worker in workers:
                if worker.is_active():
                    worker.request_stop()
            raise
    return {"roll_id": roll_id, **geometry}


@app.post("/api/demo/threads")
def demo_threads(settings: DemoThreads, roll_id: str):
    with jobs_lock:
        if not any(w.demo[3] == roll_id and w.is_active() and not w.is_stopping() for w in demo_workers):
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
        active_elsewhere = settings.workcell if any(w.is_active() for w in workers) else None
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
    active_workers = [w for w in workers if w.is_active()]
    return {"active": bool(active_workers), "roll_id": roll_id,
            "stopping": any(w.is_stopping() for w in active_workers),
            "settings": settings.dict(), "requested_threads": workers[0].requested_threads,
            "cameras": cameras, **mapped}


def camera_row(camera_id, db=None):
    if db is None:
        with closing(connect_db()) as connection:
            return camera_row(camera_id, connection)
    row = db.execute("SELECT * FROM cameras WHERE id=? AND archived=0", (camera_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "相机不存在")
    return row


def public_camera(row, *, include_run_state=True):
    run = runs.get(row["id"]) if include_run_state else None
    config = json.loads(row["config"])
    config.setdefault("scan_type", "area")
    config.setdefault("simulation_source", "reference")
    config.setdefault("simulation_sample", TISSUE_SAMPLE.name)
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
    return {"status": "ok", "engine_available": ENGINE.is_file(), "pid": os.getpid()}


def device_matches(device, camera):
    return device["mode"] == camera["mode"] and all(
        not camera[key] or camera[key] == device[key] for key in ("serial", "ip", "interface")
    )


class CardConnectionBinding(BaseModel):
    interface: str = Field(max_length=128)
    serial: str = Field(max_length=128)


@app.post("/api/devices/test-card-connection")
def test_card_connection(binding: CardConnectionBinding):
    interface, serial = binding.interface.strip(), binding.serial.strip()
    if not interface or not serial or "\x00" in interface or "\x00" in serial:
        raise HTTPException(422, "请填写有效的采集卡接口 ID 和相机序列号")
    with camera_action_lock():
        with jobs_lock:
            if any(run.is_active() and run.config.mode == "card"
                   and run.config.interface == interface and run.config.serial == serial
                   for run in runs.values()):
                raise HTTPException(409, "相机正在采集，请停止采集后再测试连接")
        return local_engine_command(["test-card-connection", serial, interface], 20, "连接测试")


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
        hardware = local_engine_command(["discover"], 20)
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
    if config.mode == "virtual_line" or config.scan_type == "line":
        line_pitch = effective_line_pitch(config)
        if line_pitch:
            height = line_pitch * config.line_height
    return config.fov_width_mm, height


def effective_line_pitch(config):
    if config.fov_width_mm and config.line_width:
        return config.fov_width_mm / config.line_width
    if config.line_pitch_mm:
        return config.line_pitch_mm
    if config.fov_height_mm and config.line_height:
        return config.fov_height_mm / config.line_height
    return None


def line_transport_speed(config):
    if config.scan_type != "line" or config.line_rate <= 0 or config.line_height <= 0:
        return None
    line_pitch = effective_line_pitch(config)
    if not line_pitch or line_pitch <= 0:
        return None
    return config.line_rate * line_pitch * 60 / 1000


def validate_camera(config, *, check_reference=True):
    virtual = config.mode == "virtual_line"
    if virtual and config.line_width > 16384:
        raise HTTPException(422, "线阵仿真的行宽最大为 16384 px")
    if virtual:
        config.scan_type = "line"
        config.sensor_mode = "color" if config.line_view == "color" else "mono"
        if config.sensor_mode == "mono" and config.line_sample == "stained":
            raise HTTPException(422, "异色脏污样例需使用彩色视角")
    recipe = config.recipe
    if config.sensor_mode == "mono" and recipe.color_stain:
        raise HTTPException(422, "黑白相机的配方不能启用异色检测")
    if recipe.color_stain and config.pixel_format == "Mono8" and not virtual:
        raise HTTPException(422, "异色检测需要 Bayer 或 RGB/BGR 彩色图像")
    sample = uses_sample_image(config)
    if sample and config.simulation_source == "white_tissue":
        validate_simulation_sample(config.simulation_sample)
    checked_recipe = recipe if check_reference and not sample else recipe.copy(update={"reference": ""})
    recipe_args(checked_recipe, virtual or not check_reference or sample,
                simulate_from_reference=bool(check_reference and config.mvs_demo_slot and config.scan_type == "area" and not sample))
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


def base_image_spec(config):
    if not uses_sample_image(config):
        return (config.recipe.reference,) if config.recipe.reference else None
    filename = config.simulation_sample if config.simulation_source == "white_tissue" else TISSUE_SAMPLE.name
    if config.mode == "virtual_line":
        return filename, config.line_width, config.line_height, config.line_view
    width, height = ((config.line_width, config.line_height) if config.scan_type == "line"
                     else (config.area_width, config.area_height))
    view = "full" if config.pixel_format == "Mono8" else "color"
    return filename, width, height, view


@contextmanager
def publish_base_mean(camera_number, config, previous=None):
    """Publish only after validation, restoring the old mean if the DB commit fails."""
    spec = base_image_spec(config)
    directory = reference_sample_directory(camera_number) / "mean"
    current = directory / "current.png"
    if not spec or (previous and spec == base_image_spec(previous) and current.is_file()):
        yield
        return
    if len(spec) == 1:
        source = saved_reference_path(spec[0])
    else:
        source = simulation_sample_path(spec[0])
        if not spec[1] or not spec[2] or (config.mode != "virtual_line" and config.pixel_format == "Auto"):
            # The SDK supplies the final dimensions and channel count at camera open.
            source = None
    directory.mkdir(parents=True, exist_ok=True)
    token = uuid4().hex
    temporary = directory / f".mirror-{token}.png"
    archived = directory / ("#current-" + time.strftime("%Y%m%d-%H%M%S") + "-" + token[:6] + ".png")
    try:
        if source:
            local_engine_command(["mirror-reference", str(source), str(temporary), *map(str, spec[1:])],
                                 90, "生成底图均值参考图")
        if current.is_symlink():
            raise HTTPException(409, "当前参考图路径无效")
        if current.exists():
            os.link(current, archived)
        try:
            if source:
                temporary.replace(current)
            else:
                current.unlink(missing_ok=True)
            yield
        except BaseException:
            if archived.exists():
                archived.replace(current)
            else:
                current.unlink(missing_ok=True)
            raise
    finally:
        temporary.unlink(missing_ok=True)


def save_camera(config, camera_id=None, revision=None):
    config.mvs_demo_slot = None
    with camera_action_lock(), jobs_lock, ExitStack() as means, closing(connect_db()) as db, db:
        config.recipe = config.recipe.copy(update=detection_thresholds(db).dict())
        run = runs.get(camera_id)
        records = db.execute("SELECT * FROM cameras WHERE archived=0").fetchall()
        current = next((row for row in records if row["id"] == camera_id), None)
        previous = None
        if current:
            previous = CameraConfig.parse_raw(current["config"])
            if (previous.mvs_demo_slot and config.mode == previous.mode and config.serial == previous.serial
                    and config.scan_type == previous.scan_type and config.sensor_mode == previous.sensor_mode):
                config.mvs_demo_slot = previous.mvs_demo_slot
        active = bool(run and run.is_active())
        if active:
            calibration_fields = {"fov_width_mm", "fov_height_mm", "line_pitch_mm", "recipe"}
            previous_values = previous.dict(exclude=calibration_fields) if previous else None
            updated_values = config.dict(exclude=calibration_fields)
            if previous_values is None or previous_values != updated_values:
                raise HTTPException(409, "采集运行中只能保存 FOV 标定；其他配置请先停止采集")
        validate_camera(config, check_reference=bool(config.recipe.reference))
        if config.recipe.reference and not uses_sample_image(config):
            validate_camera_reference(config, camera_id)
        for row in records:
            if row["id"] == camera_id:
                continue
            other = json.loads(row["config"])
            if other["mode"] != config.mode:
                continue
            same_serial = config.serial and config.serial == other["serial"].strip()
            same_ip = config.ip and config.ip == other["ip"].strip()
            same_binding = ((same_serial or same_ip) if config.mode == "gige"
                            else (same_serial and config.interface == other["interface"].strip()))
            if same_binding:
                raise HTTPException(409, "该相机已绑定到其他配置")
        if camera_id is None:
            camera_id = uuid4().hex
            db.execute("""
                INSERT INTO cameras(id, config, revision, camera_number)
                SELECT ?, ?, 1, COALESCE(MAX(camera_number), 0) + 1 FROM cameras
            """, (camera_id, config.json()))
        else:
            if current and previous.scan_type != config.scan_type:
                require_layout_scan_compatibility(db, camera_id, config.scan_type)
            layout = load_layout(db)
            if layout and camera_id in layout["cameras"]:
                camera_group(camera_id, layout, config)
            cursor = db.execute("""UPDATE cameras SET config=?, revision=revision+1,
                                enabled=CASE WHEN json_extract(config, '$.mode') <> ? THEN 0 ELSE enabled END
                                WHERE id=? AND revision=? AND archived=0""",
                                (config.json(), config.mode, camera_id, revision))
            if cursor.rowcount == 0:
                raise HTTPException(409, "相机不存在或配置版本已更新，请刷新页面")
        saved = public_camera(db.execute("SELECT * FROM cameras WHERE id=?", (camera_id,)).fetchone())
        if active:
            saved["fov_pending_restart"] = True
        means.enter_context(publish_base_mean(saved["camera_number"], config, previous))
    return saved


@app.post("/api/cameras", status_code=201)
def create_camera(config: CameraConfig):
    return save_camera(config)


@app.put("/api/cameras/{camera_id}")
def update_camera(camera_id: str, config: CameraConfig, revision: int):
    return save_camera(config, camera_id, revision)


@app.delete("/api/cameras/{camera_id}", status_code=204)
def delete_camera(camera_id: str, revision: int):
    global mvs_batch
    with camera_action_lock(), jobs_lock, collector_control_lock(), closing(connect_db()) as db:
        row = db.execute("SELECT revision FROM cameras WHERE id=? AND archived=0", (camera_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "相机不存在")
        if row["revision"] != revision:
            raise HTTPException(409, "相机配置版本已更新，请刷新页面")
        run = runs.get(camera_id)
        if run and run.is_active():
            raise HTTPException(409, "请先停止采集，再删除相机")
        layouts = [layout_public(row) for row in db.execute("SELECT * FROM camera_layouts")]
        affected = [layout for layout in layouts if camera_id in layout["cameras"]]
        selected = any(layout["selected"] for layout in affected)
        if selected:
            require_collectors_stopped()
        with db:
            for layout in affected:
                config = CameraLayout(**layout)
                config.capture_groups.pop(camera_id, None)
                for group in config.rows:
                    group.cameras = [None if member == camera_id else member for member in group.cameras]
                db.execute("UPDATE camera_layouts SET profile='custom', cameras=?, parameters=?, selected=0 WHERE id=?",
                           (json.dumps(config.cameras), config.json(exclude={"name"}), layout["id"]))
            db.execute("UPDATE cameras SET archived=1, enabled=0, revision=revision+1 WHERE id=?", (camera_id,))
            if selected:
                reset_mvs_batch(db)
        runs.pop(camera_id, None)
    return Response(status_code=204)


@app.patch("/api/cameras/{camera_id}/enabled")
def enable_camera(camera_id: str, settings: CameraEnable):
    with camera_action_lock(), jobs_lock, closing(connect_db()) as db, db:
        row = db.execute("SELECT * FROM cameras WHERE id=? AND archived=0", (camera_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "相机不存在")
        run = runs.get(camera_id)
        if not settings.enabled and run and run.is_active():
            page = "设备配置" if json.loads(row["config"])["mode"] == "virtual_line" else "MVS 相机"
            raise HTTPException(409, f"请先在「{page}」停止采集")
        db.execute("UPDATE cameras SET enabled=? WHERE id=?", (int(settings.enabled), camera_id))
        return public_camera(db.execute("SELECT * FROM cameras WHERE id=?", (camera_id,)).fetchone())


def hardware_rows(db):
    return db.execute("""SELECT * FROM cameras WHERE archived=0
        AND json_extract(config, '$.mode') <> 'virtual_line'
        ORDER BY json_extract(config, '$.station_row'),
                 json_extract(config, '$.position_x_mm'), camera_number""").fetchall()


def layout_camera_rows(db):
    return db.execute("""SELECT * FROM cameras WHERE archived=0
        ORDER BY json_extract(config, '$.station_row'),
                 json_extract(config, '$.position_x_mm'), camera_number""").fetchall()


def load_layout(db, layout_id=None):
    row = (db.execute("SELECT * FROM camera_layouts WHERE selected=1").fetchone() if layout_id is None else
           db.execute("SELECT * FROM camera_layouts WHERE id=?", (layout_id,)).fetchone())
    if row is None:
        return None
    layout = layout_public(row)
    ids = [camera_id for camera_id in layout["cameras"] if camera_id]
    layout["camera_fov_widths"] = {}
    if ids:
        marks = ",".join("?" for _ in ids)
        for camera in db.execute(f"SELECT id, config FROM cameras WHERE archived=0 AND id IN ({marks})", ids):
            config = CameraConfig.parse_raw(camera["config"])
            if config.fov_width_mm:
                layout["camera_fov_widths"][camera["id"]] = config.fov_width_mm
    return layout


def layout_public(row):
    settings = CameraLayout(name=row["name"], profile=row["profile"], cameras=json.loads(row["cameras"]),
                            **json.loads(row["parameters"]))
    return {"id": row["id"], "selected": bool(row["selected"]), "cameras": settings.cameras, **settings.dict()}


def require_idle_mvs():
    if any(run.mvs_batch and run.is_active() for run in runs.values()):
        raise HTTPException(409, "请停止所有 MVS 采集后再修改正在使用的布局")


@contextmanager
def collector_control_lock():
    directory = worker_socket(DATA).parent
    directory.mkdir(mode=0o700, exist_ok=True)
    with (directory / "control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def collectors_running():
    for socket in [worker_socket(DATA), *collector_artifacts(DATA)]:
        proc, _ = find_service(ROOT, socket=socket)
        if proc or socket.with_suffix(".systemd").exists():
            return True
    return False


def require_collectors_stopped():
    require_idle_mvs()
    if collectors_running():
        raise HTTPException(409, "请在「服务管理」停止当前布局的采集进程后再切换布局")


def require_layout_scan_compatibility(db, camera_id, scan_type):
    scan_types = {row["id"]: CameraConfig.parse_raw(row["config"]).scan_type for row in layout_camera_rows(db)}
    for row in db.execute("SELECT * FROM camera_layouts"):
        layout = layout_public(row)
        if camera_id in layout["cameras"] and any(
            member != camera_id and member in scan_types and scan_types[member] != scan_type
            for member in layout["cameras"]
        ):
            raise HTTPException(409, f"请先解除该相机在「{layout['name']}」中的绑定，布局不能混用面阵和线阵")


def validate_layout(layout, rows, require_complete=False):
    bound = {camera for camera in layout.cameras if camera is not None}
    if any(camera not in bound or not 0 <= number <= 9 for camera, number in layout.capture_groups.items()):
        raise HTTPException(422, "采集组只支持已绑定的相机，组号须为 0 到 9")
    for number, group in enumerate(layout.rows, 1):
        if len(group.cameras) > 1 and layout.overlap_mm >= layout.web_width_mm / len(group.cameras):
            raise HTTPException(422, f"第 {number} 排的横向搭接必须小于单机名义覆盖宽度")
    cameras = {r["id"]: CameraConfig.parse_raw(r["config"]) for r in rows}
    used = set()
    scan_type = None
    for camera_id in layout.cameras:
        if camera_id is None:
            if require_complete:
                raise HTTPException(409, "请先为所有相机位绑定相机")
            continue
        if camera_id in used:
            raise HTTPException(422, "同一布局中相机不能重复")
        used.add(camera_id)
        if camera_id not in cameras:
            raise HTTPException(422, "布局只支持已保存的相机")
        config = cameras[camera_id]
        if scan_type is not None and config.scan_type != scan_type:
            raise HTTPException(422, "同一布局只能绑定面阵或线阵相机")
        scan_type = config.scan_type


def selected_mvs_cameras(db):
    layout = load_layout(db)
    rows = layout_camera_rows(db) if layout else hardware_rows(db)
    if layout:
        by_id = {row["id"]: row for row in rows}
        rows = [by_id[camera_id] for camera_id in layout["cameras"] if camera_id in by_id]
    return layout, rows


@app.get("/api/camera-layouts")
def list_camera_layouts():
    with closing(connect_db()) as db:
        layouts = [layout_public(r) for r in db.execute("SELECT * FROM camera_layouts ORDER BY name, id")]
        cameras = [public_camera(row, include_run_state=False) for row in layout_camera_rows(db)]
    return {"layouts": layouts, "cameras": cameras}


def validate_group_ownership(db, config, layout_id):
    requested = set(config.capture_groups.values())
    for row in db.execute("SELECT name, parameters FROM camera_layouts WHERE id IS NOT ?", (layout_id,)):
        occupied = json.loads(row["parameters"]).get("capture_groups", {}).values()
        conflicts = requested.intersection(occupied)
        if conflicts:
            numbers = "、".join(map(str, sorted(conflicts)))
            raise HTTPException(409, f"采集组号 {numbers} 已被布局「{row['name']}」占用，请重新打开布局选择其他编号")


def save_camera_layout(config, layout_id=None, stop_collectors=False):
    if not config.name.strip():
        raise HTTPException(422, "请输入布局名称")
    for row_number, row in enumerate(config.rows, 1):
        for slot, camera_id in enumerate(row.cameras, 1):
            if camera_id is not None and camera_id not in config.capture_groups:
                raise HTTPException(422, f"请选择第 {row_number} 排相机位 {slot} 的采集组号（0 到 9）")
    with camera_action_lock():
        with jobs_lock, collector_control_lock(), closing(connect_db()) as db:
            old = load_layout(db, layout_id) if layout_id else None
            if layout_id and old is None:
                raise HTTPException(404, "布局不存在")
            selected = bool(old and old["selected"])
            if stop_collectors and not selected:
                raise HTTPException(409, "当前布局已变化，请刷新后重试")
            validate_layout(config, layout_camera_rows(db), require_complete=selected)
            validate_group_ownership(db, config, layout_id)
            needs_stop = selected and (
                any(run.mvs_batch and run.is_active() for run in runs.values())
                or (old["capture_groups"] != config.capture_groups and collectors_running())
            )
            if not needs_stop:
                return write_camera_layout(db, config, layout_id, selected)
            if not stop_collectors:
                raise HTTPException(409, "保存此布局需要停止当前布局的采集进程",
                                    headers={"X-Layout-Stop-Required": "1"})

        # ctl takes the collector lock itself. Keep the camera action lock across both steps.
        run_layout_collector_command("stop", layout_id)
        refresh_engine_state()
        with jobs_lock, collector_control_lock(), closing(connect_db()) as db:
            if load_layout(db) != old:
                raise HTTPException(409, "布局已变化，请刷新后重试")
            require_collectors_stopped()
            validate_layout(config, layout_camera_rows(db), require_complete=True)
            return write_camera_layout(db, config, layout_id, True)


def write_camera_layout(db, config, layout_id, selected):
    with db:
        parameters = config.json(exclude={"name"})
        fields = (config.name.strip(), "custom", json.dumps(config.cameras), parameters)
        if layout_id:
            db.execute("UPDATE camera_layouts SET name=?, profile=?, cameras=?, parameters=? WHERE id=?", (*fields, layout_id))
        else:
            layout_id = uuid4().hex
            db.execute("INSERT INTO camera_layouts(id,name,profile,cameras,parameters) VALUES(?,?,?,?,?)", (layout_id, *fields))
        if selected:
            reset_mvs_batch(db)
        return load_layout(db, layout_id)


@app.post("/api/camera-layouts", status_code=201)
def create_camera_layout(config: CameraLayout):
    return save_camera_layout(config)


@app.put("/api/camera-layouts/{layout_id}")
def update_camera_layout(layout_id: str, config: CameraLayout, stop_collectors: bool = False):
    return save_camera_layout(config, layout_id, stop_collectors)


@app.delete("/api/camera-layouts/{layout_id}", status_code=204)
def delete_camera_layout(layout_id: str):
    global mvs_batch
    with camera_action_lock(), jobs_lock, collector_control_lock(), closing(connect_db()) as db:
        layout = load_layout(db, layout_id)
        if layout is None:
            raise HTTPException(404, "布局不存在")
        if layout["selected"]:
            require_collectors_stopped()
        with db:
            db.execute("DELETE FROM camera_layouts WHERE id=?", (layout_id,))
            if layout["selected"]:
                reset_mvs_batch(db)
    return Response(status_code=204)


@app.put("/api/camera-layout-selection")
def select_camera_layout(selection: CameraLayoutSelection):
    setup_required = None
    with camera_action_lock():
        with jobs_lock, collector_control_lock(), closing(connect_db()) as db:
            current = load_layout(db)
            current_id = current["id"] if current else ""
            if selection.expected_layout_id is not None and selection.expected_layout_id != current_id:
                raise HTTPException(409, "当前布局已变化，请刷新后重试")
            if selection.switch_from is not None and selection.switch_from != current_id:
                raise HTTPException(409, "当前布局已变化，请重新选择")
            if current_id == (selection.layout_id or ""):
                return {"layout": current}
            layout = load_layout(db, selection.layout_id) if selection.layout_id else None
            rows = layout_camera_rows(db)
            if selection.layout_id and not layout:
                raise HTTPException(404, "布局不存在")
            if layout:
                validate_layout(CameraLayout(**layout), rows, require_complete=True)
            running = (collectors_running() or any(run.is_active() for run in runs.values())
                       or any(run.is_active() for run in demo_workers))
            if running and selection.switch_from is None:
                if not layout and selection.expected_layout_id is None:
                    require_collectors_stopped()
                    raise HTTPException(409, "请先停止采集")
                return {"confirmation_required": True, "current_layout_id": current_id, "layout": layout}
            if selection.switch_from is None and (selection.expected_layout_id is None or not layout):
                return {"layout": save_layout_selection(db, layout)}
            if layout:
                deployed = {row[0] for row in db.execute(
                    "SELECT group_id FROM layout_collector_deployments WHERE layout_id=?", (layout["id"],))}
                assigned_groups = layout["capture_groups"]
                missing_assignments = set(layout["cameras"]) - assigned_groups.keys()
                missing_deployments = set(assigned_groups.values()) - deployed
                if selection.switch_from is None and (missing_assignments or missing_deployments):
                    setup_required = {
                        "camera_ids": sorted(missing_assignments),
                        "groups": sorted(missing_deployments),
                    }
                    return {"layout": save_layout_selection(db, layout), "setup_required": setup_required}
                if missing_assignments:
                    setup_required = setup_required or {"camera_ids": [], "groups": []}
                    setup_required["camera_ids"] = sorted(missing_assignments)
                if missing_deployments:
                    setup_required = setup_required or {"camera_ids": [], "groups": []}
                    setup_required["groups"] = sorted(missing_deployments)

        # ctl acquires the same process lock itself.
        if running:
            run_layout_collector_command("stop", current_id)
            refresh_engine_state()
        with jobs_lock, collector_control_lock(), closing(connect_db()) as db:
            require_collectors_stopped()
            layout = save_layout_selection(db, layout)
        if not layout:
            return {"layout": None}
        if setup_required:
            return {"layout": layout, "setup_required": setup_required}
        try:
            run_layout_collector_command("start", layout["id"])
            refresh_engine_state()
        except HTTPException as exc:
            raise HTTPException(exc.status_code, f"已切换到「{layout['name']}」，采集组进程启动失败：{exc.detail}") from exc
        return {"layout": layout}


def save_layout_selection(db, layout):
    with db:
        db.execute("UPDATE camera_layouts SET selected=0 WHERE selected=1")
        if layout:
            db.execute("UPDATE camera_layouts SET selected=1 WHERE id=?", (layout["id"],))
        migrate_layout_collectors(db, DATA, legacy_collector_settings(db).json())
        reset_mvs_batch(db)
    return load_layout(db)


def run_layout_collector_command(action, layout_id):
    env = {**os.environ, "INSPECTION_DATA": str(DATA), "INSPECTION_ENGINE": str(ENGINE),
           "PYTHON": sys.executable, "INSPECTION_EXPECT_LAYOUT": layout_id}
    if action == "start":
        env["INSPECTION_CLEAR_SAVED_JOBS"] = "1"
    try:
        result = subprocess.run([str(ROOT / "ctl.sh"), f"collector-{action}"], cwd=ROOT,
                                env=env, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "采集进程操作超时，请查看服务状态") from exc
    except OSError as exc:
        raise HTTPException(503, f"无法调用服务控制脚本：{exc}") from exc
    if result.returncode:
        raise HTTPException(409, (result.stderr or result.stdout).strip()[-1500:])


def layout_position(layout, camera_id):
    if not layout or camera_id not in layout["cameras"]:
        return None
    for number, group in enumerate(layout["rows"], 1):
        if camera_id not in group["cameras"]:
            continue
        ordinal = group["cameras"].index(camera_id)
        slot_width = layout["web_width_mm"] / len(group["cameras"])
        widths = [layout.get("camera_fov_widths", {}).get(member) or slot_width
                  for member in group["cameras"]]
        overlap = layout["overlap_mm"]
        left = 0.0
        for prior_width in widths[:ordinal]:
            left += prior_width - overlap
        camera_width = widths[ordinal]
        return {"station_row": number, "position_x_mm": left, "position_y_mm": group["offset_mm"],
                "fov_width_mm": camera_width}


def legacy_mvs_settings(db):
    row = db.execute("SELECT config FROM mvs_workcell WHERE id=1").fetchone()
    return MvsWorkcellSettings.parse_raw(row["config"]) if row else MvsWorkcellSettings()


def collector_settings(db, group):
    layout = selected_layout(db)
    if layout:
        row = db.execute("SELECT config FROM layout_collector_settings WHERE layout_id=? AND group_id=?",
                         (layout["id"], group)).fetchone()
        if not row:
            return CollectorSettings()
    else:
        row = db.execute("SELECT config FROM collector_group_settings WHERE group_id=?", (group,)).fetchone()
        if not row:
            row = db.execute("SELECT config FROM collector_settings WHERE id=1").fetchone()
    if row:
        raw = json.loads(row["config"])
        settings = CollectorSettings.parse_obj(raw)
        # Carry forward the old CPU/GPU group policy to each camera once.
        if "camera_rates" not in raw or raw.get("camera_rates") is None:
            previous_camera_map = raw.get("camera_fps") or {}
            if previous_camera_map:
                settings.camera_rates = {
                    camera_id: CameraRateSettings(**value)
                    for camera_id, value in previous_camera_map.items()
                }
                return settings
            backend = raw.get("detection_backend", "cpu")
            previous = raw.get(backend, {})
            mode = previous.get("area_fps_mode", "camera")
            custom_fps = previous.get("custom_fps")
            settings.camera_rates = {
                camera["id"]: CameraRateSettings(area_fps_mode=mode, custom_fps=custom_fps)
                for camera in layout_group_cameras(db, group)
            }
        return settings
    return legacy_collector_settings(db)


def legacy_collector_settings(db):
    legacy = legacy_mvs_settings(db)
    baseline = CollectorProfile(**legacy.dict())
    baseline.profile = os.getenv("INSPECTION_PROFILE") == "1"
    baseline.cpu_fast_blackhat = os.getenv("INSPECTION_CPU_FAST_BLACKHAT", "1") == "1"
    return CollectorSettings(detection_backend=legacy.detection_backend, cpu=baseline,
                             gpu=GpuCollectorProfile(**(baseline.dict() | {
                                 "detect_threads": 1,
                                 "warmup": True,
                                 "fast_blackhat": os.getenv("INSPECTION_FAST_BLACKHAT") == "1",
                                 "fused_fast_blackhat": False,
                                 "batch_ccl": os.getenv("INSPECTION_BATCH_CCL") == "1",
                                 "batch_component_masks": os.getenv("INSPECTION_BATCH_COMPONENT_MASKS") == "1",
                                 "gpu_evidence_crop": False,
                                 "gpu_geometry": False,
                                 "profile_ccl": os.getenv("INSPECTION_PROFILE_CCL") == "1",
                                 "skip_on_fallback": os.getenv("INSPECTION_SKIP_ON_GPU_FALLBACK") == "1",
                             })), camera_rates={
                                 row["id"]: CameraRateSettings(area_fps_mode=legacy.area_fps_mode,
                                                               custom_fps=legacy.custom_fps)
                                 for row in hardware_rows(db)
                             })


def frame_save_settings(db):
    row = db.execute("SELECT save_original,save_ok_images FROM workbench_settings WHERE id=1").fetchone()
    return bool(row and row["save_original"]), bool(row and row["save_ok_images"])


def mvs_settings(db, group=DEFAULT_GROUP):
    settings = collector_settings(db, group)
    active = getattr(settings, settings.detection_backend)
    return ActiveCollectorProfile(**(active.dict() | {
                                      "skip_on_fallback": getattr(active, "skip_on_fallback", False)}),
                                  detection_backend=settings.detection_backend,
                                  max_evidence_images=settings.max_evidence_images,
                                  save_full_frame_on_evidence_limit=settings.save_full_frame_on_evidence_limit,
                                  speed_m_min=legacy_mvs_settings(db).speed_m_min,
                                  camera_rates=settings.camera_rates or {})


def layout_collector_groups(db):
    layout = load_layout(db)
    return sorted(set(layout["capture_groups"].values())) if layout else []


def layout_group_cameras(db, group):
    layout = load_layout(db)
    if not layout:
        return []
    assigned = layout["capture_groups"]
    cameras = []
    for row in layout_camera_rows(db):
        if assigned.get(row["id"]) != group:
            continue
        config = json.loads(row["config"])
        cameras.append({"id": row["id"], "camera_number": row["camera_number"], "name": config["name"],
                        "scan_type": config.get("scan_type", "area"),
                        "line_clock": config.get("line_clock", "internal"),
                        "fps": config.get("fps", 0), "line_rate": config.get("line_rate", 768)})
    return cameras


@app.get("/api/collector-settings")
def get_collector_settings(group: int | None = None):
    with closing(connect_db()) as db:
        groups = layout_collector_groups(db)
        if group not in groups:
            group = groups[0] if groups else None
        layout = selected_layout(db)
        deployments = current_deployment(DATA)[3]
        cameras = layout_group_cameras(db, group) if group is not None else []
        settings = collector_settings(db, group) if group is not None else None
        if settings is not None:
            saved = settings.camera_buffers or {}
            settings.camera_buffers = {camera["id"]: saved.get(camera["id"], CameraBuffers()) for camera in cameras}
            saved_rates = settings.camera_rates or {}
            settings.camera_rates = {camera["id"]: saved_rates.get(camera["id"], CameraRateSettings())
                                     for camera in cameras}
        return {"group": group, "groups": groups, "layout_id": layout["id"] if layout else None,
                "deployed_groups": [item for item in groups if item in deployments],
                "cameras": cameras, "settings": settings}


@app.put("/api/collector-settings")
def save_collector_settings(settings: CollectorSettings, group: int = DEFAULT_GROUP, layout_id: str = ""):
    settings.gpu.detect_threads = 1
    with camera_action_lock(), jobs_lock, closing(connect_db()) as db, db:
        layout = selected_layout(db)
        if not layout or layout_id != layout["id"] or group not in layout_collector_groups(db):
            raise HTTPException(409, "当前布局已变化，请重新打开采集配置")
        proc, _ = find_service(ROOT, socket=worker_socket(DATA, group, layout_id))
        if proc:
            require_online([group])
        if any(run.group == group and run.is_active() for run in runs.values()):
            raise HTTPException(409, f"请等待采集组 {group} 停止后再保存配置")
        members = {camera["id"] for camera in layout_group_cameras(db, group)}
        cameras = {camera["id"]: camera for camera in layout_group_cameras(db, group)}
        if settings.camera_buffers is None:
            settings.camera_buffers = collector_settings(db, group).camera_buffers
        elif settings.camera_buffers.keys() - members:
            raise HTTPException(422, "队列设置包含不属于当前采集组的相机，请刷新页面")
        if settings.camera_rates is None:
            settings.camera_rates = collector_settings(db, group).camera_rates
        elif settings.camera_rates.keys() - members:
            raise HTTPException(422, "采集速率设置包含不属于当前采集组的相机，请刷新页面")
        for camera_id, rate in (settings.camera_rates or {}).items():
            camera = cameras[camera_id]
            if camera["scan_type"] == "area" and rate.area_fps_mode == "custom" and rate.custom_fps is None:
                raise HTTPException(422, f"请为相机 {camera['name']} 输入自定义面阵帧率")
            if (camera["scan_type"] == "line" and camera["line_clock"] == "internal"
                    and rate.line_rate_mode == "custom" and rate.custom_line_rate is None):
                raise HTTPException(422, f"请为相机 {camera['name']} 输入自定义行频")
        db.execute("INSERT OR REPLACE INTO layout_collector_settings VALUES(?,?,?)",
                   (layout_id, group, settings.json()))
    return settings


def require_job_options(groups):
    for group in groups:
        if group_supports_job_options.get(group) is False:
            raise HTTPException(409, f"采集组 {group} 的 C++ 版本过旧，请部署新版采集进程")


def prepare_camera(row, thresholds, settings=None, layout=None, *, check_reference=True):
    cfg = CameraConfig.parse_raw(row["config"])
    cfg.recipe = cfg.recipe.copy(update=thresholds.dict())
    position = layout_position(layout, row["id"])
    if position and cfg.fov_height_mm is not None:
        cfg = cfg.copy(update=position)
    if not row["enabled"]:
        raise HTTPException(409, "请先在「设备配置」启用此相机")
    if not ENGINE.is_file():
        raise HTTPException(503, "检测引擎不存在，请先编译")
    validate_camera(cfg, check_reference=check_reference)
    if settings:
        rate = settings.camera_rates.get(row["id"], CameraRateSettings())
        if cfg.scan_type == "area" and rate.area_fps_mode == "custom":
            if rate.custom_fps is None:
                raise HTTPException(422, f"请为相机 {cfg.name} 输入自定义面阵帧率")
            cfg.fps = rate.custom_fps
        elif cfg.scan_type == "line" and cfg.line_clock == "internal" and rate.line_rate_mode == "custom":
            if rate.custom_line_rate is None:
                raise HTTPException(422, f"请为相机 {cfg.name} 输入自定义行频")
            cfg.line_rate = rate.custom_line_rate
    return cfg


def current_mvs_batch(settings):
    global mvs_batch
    if not mvs_batch or (not any(run.mvs_batch and run.is_active() for run in runs.values())
                         and not any(group_errors.values())):
        mvs_batch = MvsBatch(uuid4().hex, time.monotonic_ns() // 1_000_000,
                             MvsWorkcellSettings(speed_m_min=settings.speed_m_min))
        with closing(connect_db()) as db, db:
            db.execute("INSERT OR REPLACE INTO production_batch VALUES (1, ?)",
                       (json.dumps(mvs_batch.specification()),))
            db.execute("INSERT INTO production_rolls VALUES (?, ?, ?)",
                       (mvs_batch.id, mvs_batch.epoch_ms, mvs_batch.id))
    return mvs_batch


def prepare_camera_run(row, config, batch=None, layout=None, collection=None):
    group = camera_group(row["id"], layout, config)
    require_online([group])
    if collection and collection.save_ok_original and group_supports_save_ok_original.get(group) is False:
        raise HTTPException(409, f"采集组 {group} 尚不支持保存 OK 原图，请更新采集进程")
    buffers = None
    if layout:
        with closing(connect_db()) as db:
            buffers = (collector_settings(db, group).camera_buffers or {}).get(row["id"])
    if buffers is not None and buffers != CameraBuffers() and group_supports_pipeline_limits.get(group) is False:
        raise HTTPException(409, f"采集组 {group} 的 C++ 版本尚不支持自定义队列容量，请部署新版")
    if (batch and collection is not None and collection.warmup != (collection.detection_backend == "gpu")
            and group_supports_warmup_options.get(group) is False):
        raise HTTPException(409, f"采集组 {group} 的 C++ 版本尚不支持预热开关，请部署新版")
    return CameraRun(row["id"], config, row["revision"], mvs_batch=batch,
                     camera_number=row["camera_number"], group=group, collection=collection, buffers=buffers)


def launch_camera(row, config, batch=None, layout=None, collection=None):
    run = prepare_camera_run(row, config, batch, layout, collection)
    run.start()
    runs[row["id"]] = run


def operator_roll_map(db, roll, cameras):
    end = 0
    points = []
    for camera in cameras:
        height = camera["fov_height_mm"]
        if not height:
            continue
        params = (roll, camera["id"])
        latest = db.execute("""SELECT MAX(json_extract(result, '$.roll_y_mm')) FROM inspections
            WHERE json_extract(result, '$.mvs_batch') = ? AND camera_id = ?
            AND json_extract(result, '$.roll_y_mm') IS NOT NULL""", params).fetchone()[0]
        if latest is not None:
            end = max(end, latest + height)
    positioned = {c["id"]: c for c in cameras if c["fov_height_mm"]}
    if not positioned:
        return {"map_end_mm": 0, "defects": []}
    marks = ",".join("?" for _ in positioned)
    params = (roll, *positioned)
    # Virtual line frames are numbered from one per session, not per roll.
    origins, lengths = {}, {}
    if any(c["mode"] == "virtual_line" for c in positioned.values()):
        sessions = db.execute(f"""SELECT camera_id, run_id, MIN(json_extract(result, '$.frame')),
                MAX(json_extract(result, '$.frame')), json_extract(result, '$.fov_mm[1]')
            FROM inspections WHERE json_extract(result, '$.mvs_batch') = ? AND camera_id IN ({marks})
            AND json_extract(result, '$.position_scope') = 'simulation_session'
            GROUP BY camera_id, run_id ORDER BY MIN(id)""", params)
        for camera_id, session, first, last, height in sessions:
            if positioned[camera_id]["mode"] != "virtual_line" or not height or first is None:
                continue
            offset = lengths.get(camera_id, 0)
            origins[camera_id, session] = (first - 1) * height - offset
            lengths[camera_id] = offset + (last - first + 1) * height
            end = max(end, lengths[camera_id])
    rows = db.execute(f"""SELECT camera_id, run_id, json_extract(result, '$.defects') FROM inspections
        WHERE json_extract(result, '$.mvs_batch') = ? AND camera_id IN ({marks}) AND verdict = 'NG'
        AND (json_extract(result, '$.roll_y_mm') IS NOT NULL
             OR json_extract(result, '$.position_scope') = 'simulation_session')""", params)
    for camera_id, session, defects in rows:
        origin = origins.get((camera_id, session), 0)
        for defect in json.loads(defects or "[]"):
            x, y = defect.get("cross_mm"), defect.get("longitudinal_mm")
            if x is None or y is None or y < origin:
                continue
            end = max(end, y - origin)
            points.append({"x": x, "y": y - origin, "type": defect["type"]})
    return {"map_end_mm": end, "defects": points}


@app.get("/api/camera-run")
def camera_run_status(map_length_m: int = 30, include_map: bool = True, whole_roll: bool = False):
    if map_length_m not in (15, 30, 50):
        raise HTTPException(422, "缺陷图长度请选择 15、30 或 50 米")
    with jobs_lock, closing(connect_db()) as db:
        settings = mvs_settings(db)
        paper_settings = read_paper_change_settings(db)
        active = any(run.mvs_batch and run.is_active() for run in runs.values())
        batch = advance_automatic_paper(db, mvs_batch, active, paper_settings)
        layout, assigned = selected_mvs_cameras(db)
        collector_groups = []
        groups = current_deployment(DATA)[3]
        for group in sorted(set(groups) | set((layout or {}).get("capture_groups", {}).values())):
            profile = mvs_settings(db, group)
            deployment = groups.get(group)
            collector_groups.append({
                "group": group, "gpu": deployment.gpu if deployment else None, "pid": group_pids.get(group),
                "error": group_errors.get(group, "") if deployment else f"部署配置中没有采集组 {group}",
                "detection_backend": profile.detection_backend,
                "detect_threads": profile.effective_detect_threads, "writer_threads": profile.writer_threads,
            })
        rows = [row for row in assigned if row["enabled"]]
        scan_types = sorted({json.loads(row["config"]).get("scan_type", "area")
                             for row in (assigned if layout else rows)})
        line_speeds = []
        profile_cache = {}
        for row in (assigned if layout else rows):
            config = CameraConfig.parse_raw(row["config"])
            if config.scan_type != "line":
                continue
            target = camera_group(row["id"], layout, config)
            if target not in profile_cache:
                profile_cache[target] = mvs_settings(db, target)
            rate = profile_cache[target].camera_rates.get(row["id"], CameraRateSettings())
            run = runs.get(row["id"])
            if run and run.is_active():
                config.line_rate = run.config.line_rate
            elif config.line_clock == "internal" and rate.line_rate_mode == "custom" and rate.custom_line_rate:
                config.line_rate = rate.custom_line_rate
            speed = line_transport_speed(config)
            if speed is not None:
                line_speeds.append({"name": config.name, "speed_m_min": speed})
        cameras = [public_camera(row) for row in rows]
        for camera in cameras:
            target = camera_group(camera["id"], layout, CameraConfig(**camera))
            if target not in profile_cache:
                profile_cache[target] = mvs_settings(db, target)
            rate = profile_cache[target].camera_rates.get(camera["id"], CameraRateSettings())
            camera["area_fps_mode"] = rate.area_fps_mode
            camera["custom_fps"] = rate.custom_fps
            camera["line_rate_mode"] = rate.line_rate_mode
            camera["custom_line_rate"] = rate.custom_line_rate
        unavailable = [json.loads(row["config"])["name"] for row in assigned if not row["enabled"]]
        if layout and len(assigned) < len(layout["cameras"]):
            unavailable.append("有布局成员未配置或已改为仿真")
        for camera, row in zip(cameras, rows):
            camera["capture_group"] = layout["capture_groups"].get(row["id"]) if layout else None
            run = runs.get(row["id"])
            camera["capture_pid"] = run.pid if run and run.is_active() else None
            target = camera["capture_group"] if camera["capture_group"] is not None else next(iter(groups), DEFAULT_GROUP)
            error = (group_errors.get(target) if target in groups
                     else f"部署配置中没有采集组 {target}")
            camera["collector_available"] = target in groups and not error
            if error:
                camera.update(state="stopped", error=error)
            camera["layout_position"] = (layout_position(layout, row["id"])
                                         if camera["fov_height_mm"] is not None else None)
        results, mapped = [], {"defects": [], "gaps": []}
        map_end_mm = 0
        counts = {"OK": 0, "NG": 0, "INCOMPLETE": 0}
        if batch and cameras:
            # Keep this view scoped to enabled cameras in the current MVS run.
            ids = [camera["id"] for camera in cameras]
            marks = ",".join("?" for _ in ids)
            condition = f"json_extract(result, '$.mvs_batch') = ? AND camera_id IN ({marks})"
            recent = [(row["id"], json.loads(row["result"])) for row in db.execute(
                f"SELECT id, result FROM inspections WHERE {condition} ORDER BY id DESC LIMIT 3000",
                (batch.current_roll, *ids))]
            for _, result in recent:
                counts[result["verdict"]] += 1
            if whole_roll:
                return {"active": active, "batch": batch.current_roll, "layout": layout, "recent_counts": counts,
                        **operator_roll_map(db, batch.current_roll, cameras)}
            if not include_map:
                return {"active": active, "batch": batch.current_roll, "layout": layout, "recent_counts": counts}
            results = [result_row(row) for row in db.execute(
                f"""SELECT {RESULT_FIELDS} FROM inspections WHERE {condition} AND verdict <> 'OK'
                    ORDER BY id DESC LIMIT 30""", (batch.current_roll, *ids))]
            positioned = [{**c, "number": c["camera_number"]} for c in cameras if c["fov_height_mm"]]
            mapped = roll_map(recent, positioned, merge=False)
            position = "json_extract(result, '$.roll_y_mm')"
            bounds = []
            for camera in positioned:
                latest = db.execute(
                    f"""SELECT MAX({position}) FROM inspections
                        WHERE json_extract(result, '$.mvs_batch') = ? AND camera_id = ?
                        AND {position} IS NOT NULL""",
                    (batch.current_roll, camera["id"])).fetchone()[0]
                if latest is not None:
                    bounds.append((camera, latest + camera["fov_height_mm"]))
            map_end_mm = max((end for _, end in bounds), default=0)
            map_end_mm = max(0, map_end_mm)
            map_start_mm = max(0, map_end_mm - map_length_m * 1000)
            map_rows = []
            for camera, end in bounds:
                if end < map_start_mm:
                    continue
                map_rows.extend((row["id"], json.loads(row["result"])) for row in db.execute(
                    f"""SELECT id, result FROM inspections
                        WHERE json_extract(result, '$.mvs_batch') = ? AND camera_id = ?
                        AND {position} IS NOT NULL AND {position} >= ? AND verdict = 'NG'""",
                    (batch.current_roll, camera["id"], map_start_mm - camera["fov_height_mm"])))
            mapped["defects"] = roll_map(map_rows, positioned, merge=False,
                                         defect_window=(map_start_mm, map_end_mm))["defects"]
        roll_id = batch.current_roll if batch else None
    if not include_map:
        return {"active": active, "batch": roll_id, "layout": layout, "recent_counts": counts}
    return {"settings": settings.dict(), "active": active, "batch": roll_id,
            "cameras": cameras, "layout": layout, "unavailable": unavailable, "scan_types": scan_types,
            "line_speeds": line_speeds,
            "results": results, "recent_counts": counts,
            "collector_groups": collector_groups, "map_end_mm": map_end_mm,
            "paper_change": paper_settings.dict(), **mapped}


@app.get("/api/camera-run/controls")
def camera_run_controls():
    with jobs_lock, closing(connect_db()) as db:
        layout, rows = selected_mvs_cameras(db)
        cameras = []
        for row in rows:
            run = runs.get(row["id"])
            if not row["enabled"] or not run or not run.state.get("defect_injection"):
                continue
            cameras.append({"id": row["id"], "name": run.config.name, "recipe": run.config.recipe.dict(),
                            "session": run.session, "state": run.state.get("state"),
                            "defect_injection": run.state["defect_injection"]})
        return {"layout_id": layout["id"] if layout else "", "cameras": cameras,
                "paper_change": read_paper_change_settings(db)}


@app.put("/api/camera-run/paper-change")
def set_paper_change_settings(settings: PaperChangeSettings):
    with jobs_lock, closing(connect_db()) as db, db:
        db.execute("""INSERT INTO paper_change_settings(id, config) VALUES(1, ?)
                      ON CONFLICT(id) DO UPDATE SET config=excluded.config""", (settings.json(),))
        advance_automatic_paper(db, mvs_batch,
                                any(run.mvs_batch and run.is_active() for run in runs.values()), settings)
    return settings


@app.post("/api/camera-run/change-paper")
def change_mvs_paper(batch: str):
    global mvs_batch
    with jobs_lock, closing(connect_db()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        current = read_production_batch(db)
        if read_paper_change_settings(db).mode != "manual":
            raise HTTPException(409, "自动换纸模式下请切换为手动模式")
        if current is None or batch != current.current_roll:
            raise HTTPException(409, "当前卷已更新，请刷新后重试")
        if not any(run.mvs_batch and run.is_active() for run in runs.values()):
            require_online(current_deployment(DATA)[3])
            db.execute("DELETE FROM production_batch WHERE id=1")
            mvs_batch = None
        else:
            last = db.execute("SELECT MAX(epoch) FROM production_rolls WHERE batch=?", (current.id,)).fetchone()[0]
            epoch = max(last + 1, time.monotonic_ns() // 1_000_000)
            roll = uuid4().hex
            db.execute("INSERT INTO production_rolls VALUES (?, ?, ?)", (current.id, epoch, roll))
            mvs_batch = MvsBatch(current.id, current.epoch_ms, current.settings, roll)
        return {"batch": mvs_batch.current_roll if mvs_batch else None}


@app.put("/api/camera-run/settings")
def set_camera_run_settings(speed: WorkcellSpeed):
    with camera_action_lock(), jobs_lock, closing(connect_db()) as db, db:
        require_online(current_deployment(DATA)[3])
        if any(run.mvs_batch and run.is_active() for run in runs.values()):
            raise HTTPException(409, "请停止所有 MVS 相机后再修改工位参数")
        settings = legacy_mvs_settings(db).copy(update={"speed_m_min": speed.speed_m_min})
        db.execute("""INSERT INTO mvs_workcell(id, config) VALUES(1, ?)
                      ON CONFLICT(id) DO UPDATE SET config=excluded.config""", (settings.json(),))
    return speed


def mvs_virtual_producer_in_use():
    for maps in Path("/proc").glob("[0-9]*/maps"):
        try:
            with maps.open(errors="replace") as entries:
                if any("libMvProducerVIR.so" in entry for entry in entries):
                    return True
        except OSError:
            continue
    return False


def read_mvs_virtual_config():
    with os.fdopen(os.open(MVS_VIRTUAL_CONFIG, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
        metadata = os.fstat(source.fileno())
        if not stat.S_ISREG(metadata.st_mode):
            raise OSError("MVS virtual configuration is not a regular file")
        return source.read(), metadata


def check_mvs_virtual_access(pending, recover_access):
    serials = {config.serial for _, config in pending
               if config.mode == "gige" and re.fullmatch(r"Vir[0-9]+", config.serial)}
    if not serials:
        return []
    try:
        original, metadata = read_mvs_virtual_config()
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
    if any(run.mvs_batch and run.is_active() for run in runs.values()) or mvs_virtual_producer_in_use():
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
    with camera_action_lock(), jobs_lock, closing(connect_db()) as db:
        _, assigned = selected_mvs_cameras(db)
        pending = []
        for row in assigned:
            config = CameraConfig.parse_raw(row["config"])
            if row["enabled"] and config.mode == "gige" and config.serial in serials:
                run = runs.get(row["id"])
                if run and run.is_active():
                    raise HTTPException(409, "请先停止目标相机采集")
                pending.append((row, config))
        if {config.serial for _, config in pending} != serials:
            raise HTTPException(409, "相机已变更，请刷新后重试")
        disconnected = check_mvs_virtual_access(pending, recover_access=True)
        for row, _ in pending:
            run = runs.get(row["id"])
            if run and run.access_blocked:
                collector_rpc("ack_access", group=run.group, id=row["id"])
        return {"disconnected": disconnected}


@app.post("/api/camera-run/{action}")
@app.post("/api/camera-run/groups/{group}/{action}")
def control_camera_run(action: Literal["start", "stop"], group: int | None = None,
                       layout_id: str | None = None):
    with camera_action_lock():
        if layout_id is not None and current_deployment(DATA)[0] != layout_id:
            raise HTTPException(409, "当前布局已变化，请刷新 MVS 相机页面")
        result = apply_camera_run_action(action, group)
        if "count" not in result:
            for target, settings in result.items():
                validate_detection_backend(settings, target)
            return apply_camera_run_action(action, group, gpu_checked=True)
        return result


def apply_camera_run_action(action, group, *, gpu_checked=False, plan_only=False):
    with jobs_lock, closing(connect_db()) as db:
        layout, assigned = selected_mvs_cameras(db)
        if group is not None:
            assigned = [row for row in assigned if layout and layout["capture_groups"].get(row["id"]) == group]
            if not assigned:
                raise HTTPException(404, "当前布局没有该采集组")
        if action == "start" and layout:
            validate_layout(CameraLayout(**layout), layout_camera_rows(db), require_complete=True)
            unavailable = [json.loads(row["config"])["name"] for row in assigned if not row["enabled"]]
            if unavailable:
                raise HTTPException(409, "请先启用布局成员：" + "、".join(unavailable))
        rows = [row for row in assigned if row["enabled"]]
        if group is not None:
            require_online([group])
        if action == "stop":
            for row in rows:
                run = runs.get(row["id"])
                if run:
                    run.request_stop()
            return {"count": len(rows)}
        if not rows:
            raise HTTPException(409, "请先启用至少一台 MVS 相机")
        thresholds = detection_thresholds(db)
        pending = []
        profiles = {}
        for row in rows:
            run = runs.get(row["id"])
            if run and run.is_active():
                if run.is_stopping():
                    raise HTTPException(409, "部分相机正在停止，请稍后启动")
                continue
            target = camera_group(row["id"], layout, CameraConfig.parse_raw(row["config"]))
            if target not in profiles:
                profiles[target] = mvs_settings(db, target)
                profiles[target].save_ok_original, profiles[target].save_ok_images = frame_save_settings(db)
            settings = profiles[target]
            pending.append((row, prepare_camera(row, thresholds, settings, layout), settings))
        require_online(profiles)
        require_job_options(profiles)
        gpu_groups = {target: settings for target, settings in profiles.items() if settings.detection_backend == "gpu"}
        if gpu_groups and not gpu_checked:
            return gpu_groups
        stale = check_mvs_virtual_access([(row, config) for row, config, _ in pending], recover_access=False)
        if stale:
            return {"count": 0, "recovery_required": stale}
        if pending:
            batch_settings = pending[0][2]
            if all(config.scan_type == "line" for _, config, _ in pending):
                speed = line_transport_speed(pending[0][1])
                if speed:
                    batch_settings = batch_settings.copy(update={"speed_m_min": speed})
            batch = current_mvs_batch(batch_settings)
            if plan_only:
                jobs = [detection_target(prepare_camera_run(row, config, batch, layout, settings))
                        for row, config, settings in pending]
                return {"count": len(jobs), "jobs": jobs}
            started = []
            try:
                for row, config, settings in pending:
                    launch_camera(row, config, batch, layout, settings)
                    started.append(runs[row["id"]])
            except HTTPException:
                for run in started:
                    try:
                        run.request_stop()
                    except HTTPException:
                        LOG.exception("Cannot roll back camera start %s", run.camera_id)
                raise
        return {"count": len(pending)}


class DetectionPlanRequest(BaseModel):
    batch_number: str | None = Field(default=None, min_length=1, max_length=100)
    action: Literal["start"]
    layout_id: str
    group: int | None = Field(default=None, ge=0, le=9)


def detection_target(run):
    socket = worker_socket(DATA, run.group, current_deployment(DATA)[0])
    return {"socket": str(socket), "group": run.group, "id": run.camera_id,
            "job": run.specification()}


@app.post("/api/internal/detection-plan", include_in_schema=False)
async def prepare_detection_plan(plan: DetectionPlanRequest, request: Request):
    token = os.environ.get("INSPECTION_NATIVE_TOKEN")
    provided = request.headers.get("x-inspection-native-token", "")
    if not token or not hmac.compare_digest(token.encode(), provided.encode()):
        raise HTTPException(404, "Not Found")
    return await asyncio.to_thread(build_detection_plan, plan)


def build_detection_plan(plan):
    # The C++ service holds camera-actions.lock through plan preparation and execution.
    refresh_engine_state()
    if current_deployment(DATA)[0] != plan.layout_id:
        raise HTTPException(409, "当前布局已变化，请刷新采集检测页面")
    options = {"plan_only": True}
    result = apply_camera_run_action(plan.action, plan.group, **options)
    if "count" not in result:
        for target, settings in result.items():
            validate_detection_backend(settings, target)
        result = apply_camera_run_action(plan.action, plan.group, gpu_checked=True, **options)
    if plan.batch_number:
        for target in result.get("jobs", []):
            target["job"]["batch_number"] = plan.batch_number
    return result


@app.post("/api/cameras/{camera_id}/defect-injection")
def control_defect_injection(camera_id: str, request: DefectInjectionRequest, layout_id: str | None = None):
    with camera_action_lock(), jobs_lock:
        deployment = current_deployment(DATA)
        if layout_id is not None and (deployment[0] or "") != layout_id:
            raise HTTPException(409, "当前布局已变化，请刷新 MVS 相机页面")
        run = runs.get(camera_id)
        if not run or not run.is_active() or run.is_stopping() or run.session != request.session:
            raise HTTPException(409, "采集会话已变化，请重新打开缺陷注入")
        if not run.state.get("defect_injection"):
            raise HTTPException(409, "当前采集不支持缺陷注入")
        if request.use_detection_limits and "use_detection_limits" not in run.state["defect_injection"]:
            raise HTTPException(409, "请更新并重启采集组以使用按检测配置注入")
        run.update(collector_rpc("defect_injection", group=run.group, deployment=deployment,
                                 id=camera_id, **request.dict(exclude_none=True)))
        return run.state["defect_injection"]


@app.post("/api/reference-sample-captures")
def start_reference_sample_capture(request: ReferenceSampleCapture):
    refresh_engine_state()
    with camera_action_lock(), jobs_lock, closing(connect_db()) as db:
        active = [run for run in runs.values() if run.is_active() and run.state.get("state") == "capturing"]
        if not active:
            raise HTTPException(409, "请先启动需要采集参考样图的相机")
        if any(int(run.state.get("reference_capture_saved", 0) or 0) <
               int(run.state.get("reference_capture_limit", 0) or 0) for run in active):
            raise HTTPException(409, "已有相机正在采集参考样图，请等待完成")
        started = []
        for run in active:
            row = db.execute("SELECT camera_number FROM cameras WHERE id=? AND archived=0", (run.camera_id,)).fetchone()
            if row is None:
                continue
            directory = DATA / "reference-samples" / str(row["camera_number"]) / ("capture-" + uuid4().hex)
            directory.mkdir(parents=True, exist_ok=False)
            result = collector_rpc("reference_capture", group=run.group, id=run.camera_id,
                                   count=request.count, directory=str(directory))
            started.append({"camera_id": run.camera_id, "camera_number": row["camera_number"],
                            "count": request.count,
                            "saved": result.get("public", {}).get("reference_capture_saved", 0)})
        return {"captures": started}


@app.get("/api/reference-sample-captures")
def reference_sample_capture_status():
    with jobs_lock:
        captures = []
        for run in runs.values():
            limit = int(run.state.get("reference_capture_limit", 0) or 0)
            if limit:
                captures.append({"camera_id": run.camera_id, "camera_number": run.camera_number,
                                 "limit": limit,
                                 "saved": int(run.state.get("reference_capture_saved", 0) or 0)})
        return {"captures": captures}


@app.post("/api/cameras/{camera_id}/{action}")
def control_camera(camera_id: str, action: Literal["start", "stop", "trigger"],
                   layout_id: str | None = None):
    with camera_action_lock():
        if layout_id is not None and current_deployment(DATA)[0] != layout_id:
            raise HTTPException(409, "当前布局已变化，请刷新 MVS 相机页面")
        result = apply_camera_action(camera_id, action)
        if isinstance(result, tuple):
            settings, target = result
            validate_detection_backend(settings, target)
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
            if run and run.is_active() and run.is_stopping():
                raise HTTPException(409, "采集正在停止，请稍后再启动")
            if not run or not run.is_active():
                with closing(connect_db()) as db:
                    raw = CameraConfig.parse_raw(row["config"])
                    virtual = raw.mode == "virtual_line"
                    candidate_layout = load_layout(db)
                    layout = candidate_layout if not virtual or (
                        candidate_layout and camera_id in candidate_layout["cameras"]
                    ) else None
                    if layout and camera_id not in layout["cameras"]:
                        raise HTTPException(409, "此相机不在当前选用的布局内")
                    if layout:
                        validate_layout(CameraLayout(**layout), layout_camera_rows(db), require_complete=True)
                    target = camera_group(camera_id, layout, raw)
                    settings = mvs_settings(db, target)
                    settings.save_ok_original, settings.save_ok_images = frame_save_settings(db)
                    config = prepare_camera(row, detection_thresholds(db), settings, layout)
                require_online([target])
                require_job_options([target])
                if settings.detection_backend == "gpu" and not gpu_checked:
                    return settings, target
                stale = check_mvs_virtual_access([(row, config)], recover_access=False)
                if stale:
                    return {"recovery_required": stale}
                batch = None if virtual and layout is None else current_mvs_batch(settings)
                launch_camera(row, config, batch, layout, settings)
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


def reference_draft_path(draft_id):
    if not re.fullmatch(r"[0-9a-f]{32}", draft_id):
        raise HTTPException(404, "参考图预览不存在")
    return DATA / "references" / f".draft-{draft_id}.png"


def require_camera_stopped(camera_id, group):
    require_online([group])
    run = runs.get(camera_id)
    if run and run.is_active():
        raise HTTPException(409, "请先停止该相机，再采集或保存参考图")


@app.post("/api/reference-captures/{camera_id}")
def capture_reference(camera_id: str, layout_id: str | None = None):
    with camera_action_lock():
        refresh_engine_state()
        with jobs_lock, closing(connect_db()) as db:
            row = camera_row(camera_id, db)
            layout = load_layout(db)
            active_layout_id = layout["id"] if layout else ""
            if ((layout_id is not None and active_layout_id != layout_id)
                    or (layout and camera_id not in layout["cameras"])):
                raise HTTPException(409, "当前布局已变化，请确认相机属于当前布局")
            layout_id = active_layout_id
            raw = CameraConfig.parse_raw(row["config"])
            if raw.mode == "virtual_line":
                raise HTTPException(422, "只有 MVS 相机支持从设备采集参考图")
            group = camera_group(camera_id, layout, raw)
            require_camera_stopped(camera_id, group)
            config = prepare_camera(row, detection_thresholds(db), mvs_settings(db, group), layout, check_reference=False)
        draft_id = uuid4().hex
        draft = reference_draft_path(draft_id)
        with tempfile.TemporaryDirectory(prefix="reference-sample-", dir=DATA / "references") as directory:
            sample = Path(directory) / "frame.png"
            # Keep the normal SDK parameter positions. The reference command never uses a detection recipe.
            args = hardware_capture_args(config, ["", "0", "0", "0", "0", ""], reference_only=True)
            args.append(f"--offset-x={config.offset_x}")
            args[0], args[6] = "capture-reference", str(sample)
            try:
                result = engine_command(args, 20, group)
            except HTTPException as exc:
                if exc.status_code == 422 and exc.detail == "不支持该引擎命令":
                    raise HTTPException(409, f"采集组 {group} 的 C++ 版本不支持采集参考图，请更新并重启该组进程") from exc
                raise
            expected = (config.area_width, config.area_height) if config.scan_type == "area" else (
                config.line_width, config.line_height)
            if any(size and result.get(key) != size for key, size in zip(("width", "height"), expected)):
                raise HTTPException(422, "相机返回的图像尺寸与配置不同，请确认设备输出完整帧")
            if not sample.is_file():
                raise HTTPException(502, "采集进程没有返回参考图")
            try:
                with closing(connect_db()) as db, db:
                    previous = db.execute("SELECT id FROM reference_captures WHERE camera_id=?", (camera_id,)).fetchall()
                    db.execute("DELETE FROM reference_captures WHERE camera_id=?", (camera_id,))
                    db.execute("INSERT INTO reference_captures VALUES(?,?,?,?)",
                               (draft_id, camera_id, row["revision"], layout_id))
                    sample.rename(draft)
            except BaseException:
                draft.unlink(missing_ok=True)
                raise
        for item in previous:
            reference_draft_path(item["id"]).unlink(missing_ok=True)
    return {"id": draft_id, "preview": f"/api/reference-captures/drafts/{draft_id}", **result}


@app.get("/api/reference-captures/drafts/{draft_id}")
def preview_reference_capture(draft_id: str):
    path = reference_draft_path(draft_id)
    with closing(connect_db()) as db:
        exists = db.execute("SELECT 1 FROM reference_captures WHERE id=?", (draft_id,)).fetchone()
    if not exists or not path.is_file():
        raise HTTPException(404, "参考图预览不存在，请重新采集")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.post("/api/reference-captures/drafts/{draft_id}/save")
def save_reference_capture(draft_id: str):
    draft = reference_draft_path(draft_id)
    target = DATA / "references" / draft_id
    linked = False
    with camera_action_lock():
        refresh_engine_state()
        try:
            with jobs_lock, ExitStack() as means, closing(connect_db()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                sample = db.execute("SELECT * FROM reference_captures WHERE id=?", (draft_id,)).fetchone()
                if not sample or not draft.is_file():
                    raise HTTPException(404, "参考图预览不存在，请重新采集")
                row = camera_row(sample["camera_id"], db)
                layout = load_layout(db)
                if row["revision"] != sample["revision"] or (layout["id"] if layout else "") != sample["layout_id"]:
                    raise HTTPException(409, "相机配置或布局已变化，请重新采集参考图")
                config = CameraConfig.parse_raw(row["config"])
                require_camera_stopped(row["id"], camera_group(row["id"], layout, config))
                config.recipe.reference = draft_id
                os.link(draft, target)
                linked = True
                db.execute("INSERT INTO reference_files VALUES(?,?)",
                           (draft_id, reference_filename(config.name + "-参考图.png")))
                db.execute("UPDATE cameras SET config=?, revision=revision+1 WHERE id=?", (config.json(), row["id"]))
                db.execute("DELETE FROM reference_captures WHERE id=?", (draft_id,))
                means.enter_context(publish_base_mean(row["camera_number"], config))
        except BaseException:
            if linked:
                target.unlink(missing_ok=True)
            raise
        draft.unlink(missing_ok=True)
    return {"reference": draft_id}


@app.delete("/api/reference-captures/drafts/{draft_id}", status_code=204)
def discard_reference_capture(draft_id: str):
    draft = reference_draft_path(draft_id)
    with camera_action_lock(), closing(connect_db()) as db, db:
        db.execute("DELETE FROM reference_captures WHERE id=?", (draft_id,))
        draft.unlink(missing_ok=True)
    return Response(status_code=204)


@app.post("/api/references")
async def add_reference(request: Request):
    reference = uuid4().hex
    path = DATA / "references" / reference
    await write_upload(request, path)
    try:
        info = await asyncio.to_thread(reference_image_info, path)
        filename = reference_filename(unquote(request.headers.get("x-reference-filename", "")))
        if filename:
            await asyncio.to_thread(store_reference_name, reference, filename)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return {"reference": reference, "original_name": filename, "path": str(path), **info}


def reference_filename(filename):
    basename = filename.replace("\\", "/").rsplit("/", 1)[-1]
    return "".join(character for character in basename if character.isprintable()).strip()[:255]


def store_reference_name(reference, filename):
    with closing(connect_db()) as db, db:
        db.execute("INSERT INTO reference_files VALUES(?,?)", (reference, filename))


def reference_original_name(reference):
    with closing(connect_db()) as db:
        row = db.execute("SELECT original_name FROM reference_files WHERE id=?", (reference,)).fetchone()
    return row["original_name"] if row else ""


def saved_reference_path(reference):
    if not re.fullmatch(r"[0-9a-f]{32}", reference):
        raise HTTPException(404, "参考图不存在")
    path = DATA / "references" / reference
    if not path.is_file():
        raise HTTPException(404, "参考图不存在")
    return path


def reference_sample_directory(camera_number):
    if not re.fullmatch(r"[1-9][0-9]{0,8}", str(camera_number)):
        raise HTTPException(404, "相机不存在")
    return DATA / "reference-samples" / str(camera_number)


def require_reference_sample_camera(camera_number):
    with closing(connect_db()) as db:
        row = db.execute("SELECT 1 FROM cameras WHERE camera_number=? AND archived=0", (camera_number,)).fetchone()
    if row is None:
        raise HTTPException(404, "相机不存在")


def activate_reference_sample(camera_number, image_path):
    with camera_action_lock(), closing(connect_db()) as db, db:
        row = db.execute("SELECT * FROM cameras WHERE camera_number=? AND archived=0", (camera_number,)).fetchone()
        if row is None:
            raise HTTPException(404, "相机不存在")
        reference = uuid4().hex
        target = DATA / "references" / reference
        shutil.copyfile(image_path, target)
        config = CameraConfig.parse_raw(row["config"])
        if not config.recipe.reference:
            config.recipe.reference = reference
        db.execute("INSERT INTO reference_files VALUES(?,?)",
                   (reference, reference_filename(f"camera-{camera_number}-reference.png")))
        db.execute("UPDATE cameras SET config=?, revision=revision+1 WHERE id=?", (config.json(), row["id"]))
        return reference


def copy_reference_sample(image_path, filename):
    reference = uuid4().hex
    shutil.copyfile(image_path, DATA / "references" / reference)
    with closing(connect_db()) as db, db:
        db.execute("INSERT INTO reference_files VALUES(?,?)", (reference, reference_filename(filename)))
    return reference


def reference_image_info(path):
    info = reference_image_command(["validate-reference", str(path)], 15)
    if not all(key in info for key in ("width", "height", "bits", "channels")):
        raise HTTPException(409, "当前采集进程版本不支持参考图尺寸和格式检查，请更新后重试")
    info["sha256"] = file_sha256(path)
    return info


@lru_cache(maxsize=4096)
def cached_file_sha256(path, mtime_ns, ctime_ns, size, inode):
    digest = hashlib.sha256()
    with open(path, "rb") as image:
        for block in iter(lambda: image.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_sha256(path):
    path = Path(path)
    metadata = path.stat()
    return cached_file_sha256(str(path.resolve()), metadata.st_mtime_ns, metadata.st_ctime_ns,
                              metadata.st_size, metadata.st_ino)


def reference_image_command(args, timeout):
    try:
        result = engine_command(args, timeout)
        if args[0] != "validate-reference" or "width" in result:
            return result
    except HTTPException as exc:
        if exc.status_code != 503 and exc.detail != "不支持该引擎命令":
            raise
    # Image-only operations can also run while the camera group processes are stopped.
    try:
        process = subprocess.run([str(ENGINE), *args], cwd=ROOT, timeout=timeout,
                                 stdin=subprocess.DEVNULL, capture_output=True, text=True)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "参考图处理超时") from exc
    except OSError as exc:
        raise HTTPException(503, "参考图处理需要已编译的检测引擎") from exc
    if process.returncode:
        diagnostic = process.stderr.strip().splitlines()
        raise HTTPException(422, diagnostic[-1] if diagnostic else "无法处理参考图")
    try:
        return json.loads(process.stdout)
    except ValueError as exc:
        raise HTTPException(502, "参考图结果格式无效") from exc


def validate_camera_reference(config, camera_id):
    info = reference_image_info(saved_reference_path(config.recipe.reference))
    validate_camera_reference_info(config, camera_id, info)


def validate_camera_reference_info(config, camera_id, info):
    width, height = ((config.line_width, config.line_height) if config.scan_type == "line"
                     else (config.area_width, config.area_height))
    run = runs.get(camera_id)
    if run and run.state.get("frame_size"):
        actual_width, actual_height = run.state["frame_size"]
        width, height = width or actual_width, height or actual_height
    required_channels = (3 if config.recipe.color_stain or config.sensor_mode == "color"
                         else 1 if config.sensor_mode == "mono" or config.pixel_format == "Mono8"
                         else 3 if config.pixel_format != "Auto" else None)
    if (width and info["width"] != width) or (height and info["height"] != height):
        raise HTTPException(422, "参考图尺寸与相机目标帧尺寸不同，请先确认裁剪或补齐")
    if info["bits"] != 8 or info["channels"] not in (1, 3) or (
            required_channels is not None and info["channels"] != required_channels):
        raise HTTPException(422, "参考图须转换成相机模式对应的 8 位灰度图或 24 位彩色图（每通道 8 位），请先确认转换")


@app.get("/api/references/{reference}")
def get_reference_image_info(reference: str):
    path = saved_reference_path(reference)
    return {**reference_image_info(path), "original_name": reference_original_name(reference), "path": str(path)}


@app.get("/api/references/{reference}/image")
def reference_image_file(reference: str, download: bool = False):
    path = saved_reference_path(reference)
    return serve_image_file(path, download, reference_name=f"reference-{reference}")


@app.get("/api/reference-samples/cameras")
def list_reference_sample_cameras():
    with closing(connect_db()) as db:
        rows = db.execute("SELECT id, camera_number, config FROM cameras WHERE archived=0 ORDER BY camera_number").fetchall()
    return {"cameras": [{"id": row["id"], "camera_number": row["camera_number"],
                          "name": json.loads(row["config"])["name"]} for row in rows]}


@app.get("/api/reference-samples/{camera_number}")
def list_reference_samples(camera_number: int):
    directory = reference_sample_directory(camera_number)
    if not directory.is_dir(): return {"images": []}
    images = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SAMPLE_IMAGE_SUFFIXES or path.is_symlink(): continue
        relative = path.relative_to(directory).as_posix()
        images.append({"name": path.name, "path": relative,
                       "current": path.name == "current.png" and path.parent.name == "mean",
                       "sha256": file_sha256(path),
                       "image": f"/api/reference-samples/{camera_number}/image/{quote(relative, safe='/')}"})
    return {"images": images}


@app.get("/api/reference-samples/{camera_number}/mean/current")
def current_reference_sample_mean(camera_number: int):
    require_reference_sample_camera(camera_number)
    path = reference_sample_directory(camera_number) / "mean" / "current.png"
    if path.is_symlink() or not path.is_file():
        raise HTTPException(404, "此相机没有未归档的采集均值图")
    return {**reference_image_info(path), "name": path.name, "path": str(path),
            "image": f"/api/reference-samples/{camera_number}/image/mean/current.png"}


thumbnail_slots = threading.BoundedSemaphore(2)


@lru_cache(maxsize=128)
def reference_thumbnail(path, digest):
    # The digest invalidates cached previews when current.png is replaced.
    return encode_thumbnail(path, (640, 360))


def encode_thumbnail(source, size):
    try:
        with thumbnail_slots, Image.open(source) as image:
            image.thumbnail(size, Image.Resampling.LANCZOS)
            output = BytesIO()
            image.convert("RGB").save(output, "JPEG", quality=85)
            return output.getvalue()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "无法生成图片缩略图") from exc


@app.get("/api/reference-samples/{camera_number}/image/{relative_path:path}")
def reference_sample_image(camera_number: int, relative_path: str, download: bool = False,
                           thumbnail: bool = False, v: str = ""):
    directory = reference_sample_directory(camera_number).resolve()
    candidate = directory / relative_path
    if candidate.is_symlink(): raise HTTPException(404, "参考样图不存在")
    path = candidate.resolve()
    if directory not in path.parents or not path.is_file() or path.suffix.lower() not in SAMPLE_IMAGE_SUFFIXES:
        raise HTTPException(404, "参考样图不存在")
    if thumbnail and not download:
        digest = file_sha256(path)
        cache = "private, max-age=86400" if v == digest else "no-store"
        return Response(reference_thumbnail(path, digest), media_type="image/jpeg", headers={"Cache-Control": cache})
    return serve_image_file(path, download)


@app.delete("/api/reference-samples/{camera_number}/image/{relative_path:path}", status_code=204)
def delete_reference_sample(camera_number: int, relative_path: str):
    directory = reference_sample_directory(camera_number).resolve()
    candidate = directory / relative_path
    if candidate.is_symlink(): raise HTTPException(404, "参考样图不存在")
    path = candidate.resolve()
    if directory not in path.parents or path.name == "current.png" or not path.is_file():
        raise HTTPException(409 if path.name == "current.png" else 404, "当前生效参考图不能删除" if path.name == "current.png" else "参考样图不存在")
    path.unlink()
    return Response(status_code=204)


@app.post("/api/reference-samples/{camera_number}/mean")
def make_reference_sample_mean(camera_number: int, request: ReferenceSampleMeanRequest):
    require_reference_sample_camera(camera_number)
    directory = reference_sample_directory(camera_number)
    root = directory.resolve()
    selected = []
    seen = set()
    for relative_path in request.paths:
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise HTTPException(422, "参考样图路径无效")
        candidate = directory / relative
        try:
            source = candidate.resolve(strict=True)
        except OSError:
            raise HTTPException(404, "部分选中的参考样图已不存在")
        resolved_parts = source.relative_to(root).parts if root in source.parents else ()
        if (root not in source.parents or source == root or candidate.is_symlink() or
                not resolved_parts or resolved_parts[0] == "mean" or source.name.startswith("#") or
                source.suffix.lower() not in SAMPLE_IMAGE_SUFFIXES or not source.is_file()):
            raise HTTPException(422, "均值处理仅支持未归档的采集样图")
        if source in seen:
            raise HTTPException(422, "选中的参考样图不能重复")
        seen.add(source)
        selected.append(source)
    directory.mkdir(parents=True, exist_ok=True)
    mean_dir = directory / "mean"
    mean_dir.mkdir(exist_ok=True)
    temporary = mean_dir / (".mean-" + uuid4().hex + ".png")
    try:
        with tempfile.TemporaryDirectory(prefix="reference-mean-") as staging:
            staging_dir = Path(staging)
            for index, source in enumerate(selected):
                shutil.copyfile(source, staging_dir / f"{index:05d}{source.suffix.lower()}")
            reference_image_command(["mean-reference-samples", str(staging_dir), str(temporary)], 90)
        current = mean_dir / "current.png"
        if current.exists():
            backup = mean_dir / ("#current-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6] + ".png")
            current.rename(backup)
        temporary.rename(current)
        reference = activate_reference_sample(camera_number, current)
        return {"reference": reference, "path": str(current)}
    finally:
        temporary.unlink(missing_ok=True)


@app.post("/api/reference-samples/{camera_number}/upload")
async def upload_reference_sample(camera_number: int, request: Request, activate: bool = True):
    require_reference_sample_camera(camera_number)
    directory = reference_sample_directory(camera_number)
    mean_dir = directory / "mean"
    mean_dir.mkdir(parents=True, exist_ok=True)
    temporary = mean_dir / (".upload-" + uuid4().hex + ".png")
    await write_upload(request, temporary)
    try:
        info = await asyncio.to_thread(reference_image_info, temporary)
        current = mean_dir / "current.png"
        if current.exists():
            backup = mean_dir / ("#current-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6] + ".png")
            current.rename(backup)
        temporary.rename(current)
        reference = (await asyncio.to_thread(activate_reference_sample, camera_number, current) if activate else
                     await asyncio.to_thread(copy_reference_sample, current, f"camera-{camera_number}-upload.png"))
        return {"reference": reference, "path": str(current), **info}
    finally:
        temporary.unlink(missing_ok=True)


def serve_image_file(path, download, *, reference_name=None):
    info = reference_image_info(path)
    formats = {"PNG": ("image/png", "png"), "JPEG": ("image/jpeg", "jpg"),
               "BMP": ("image/bmp", "bmp"), "WebP": ("image/webp", "webp"), "TIFF": ("image/tiff", "tif")}
    media, extension = formats.get(info["format"], ("application/octet-stream", "img"))
    filename = f"{reference_name}.{extension}" if reference_name else path.name
    if download or media in ("image/png", "image/jpeg", "image/bmp", "image/webp"):
        return FileResponse(path, media_type=media, filename=filename,
                            content_disposition_type="attachment" if download else "inline")
    directory = tempfile.TemporaryDirectory(prefix="reference-preview-", dir=DATA / "references")
    output = Path(directory.name) / "preview.png"
    try:
        reference_image_command(["adapt-reference", str(path), str(output), "0", "0", "auto"], 20)
        if not output.is_file():
            raise HTTPException(502, "检测引擎没有返回参考图预览")
    except BaseException:
        directory.cleanup()
        raise
    return FileResponse(output, media_type="image/png", background=BackgroundTask(directory.cleanup))


@app.post("/api/references/{reference}/adapt")
def adapt_reference_image(reference: str, settings: ReferenceAdaptation):
    original = saved_reference_path(reference)
    original_name = reference_original_name(reference)
    adapted = uuid4().hex
    target = DATA / "references" / adapted
    with tempfile.TemporaryDirectory(prefix="reference-adapt-", dir=DATA / "references") as directory:
        output = Path(directory) / "adapted.png"
        result = reference_image_command(["adapt-reference", str(original), str(output), str(settings.width),
                                          str(settings.height), settings.color], 20)
        if not output.is_file():
            raise HTTPException(502, "检测引擎没有返回调整后的参考图")
        output.rename(target)
    if original_name:
        try:
            store_reference_name(adapted, original_name)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    return {"reference": adapted, "original_name": original_name, "path": str(target),
            "sha256": file_sha256(target), **result}


@app.post("/api/replay")
async def replay(request: Request, black_spot: bool = True, hair: bool = True, damage: bool = False,
                 reference: str = "", color_stain: bool = False,
                 fov_width_mm: float | None = Query(None, gt=0, le=100000),
                 fov_height_mm: float | None = Query(None, gt=0, le=100000)):
    with closing(connect_db()) as db:
        lossless, save_ok_images = frame_save_settings(db)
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
            saved = await asyncio.to_thread(
                engine_command, ["replay", str(image), str(path), *args, *fov, *physical_args(recipe),
                      str(recipe.stain_area_mm2), detection_options(recipe)], 60,
                detection_options={"save_ok_original": lossless, "save_ok_images": save_ok_images},
                record={"run": run_id, "recipe": recipe.dict()})
            with closing(connect_db()) as db:
                row = db.execute(f"SELECT {RESULT_FIELDS} FROM inspections WHERE id=?", (saved["id"],)).fetchone()
                return result_row(row)
        finally:
            image.unlink(missing_ok=True)
            if not any(path.iterdir()):
                path.rmdir()
    finally:
        replay_slots.release()


@app.post("/api/detection-trials")
async def detection_trial(request: Request, camera_id: str, compare: bool = False, filename: str = "",
                          source_trial_id: str | None = None, warmup: bool = True,
                          repeats: int = Query(3, ge=1, le=100),
                          defect_type: Literal["", "black_spot", "hair", "damage", "color_stain"] = ""):
    started = time.perf_counter()
    try:
        thresholds = DetectionThresholds.parse_raw(request.headers.get("X-Detection-Thresholds", ""))
    except ValueError as exc:
        raise HTTPException(422, "试检参数无效，请检查缺陷检测配置") from exc
    with closing(connect_db()) as db:
        row = camera_row(camera_id, db)
        config = CameraConfig.parse_raw(row["config"])
        if defect_type and not getattr(config.recipe, defect_type):
            raise HTTPException(422, "所选缺陷类型未在该相机上启用")
        layout = load_layout(db)
        group = camera_group(camera_id, layout, config)
        position = layout_position(layout, camera_id)
        if position and config.fov_height_mm is not None:
            config = config.copy(update=position)
        profile = mvs_settings(db, group)
        variants = {"current": thresholds}
        if compare:
            variants = {"saved": detection_thresholds(db), **variants}
    fov = effective_fov(config)
    width, height = ((config.line_width, config.line_height) if config.scan_type == "line" else
                     (config.area_width, config.area_height))
    color = config.sensor_mode
    if color == "auto":
        color = {"Mono8": "mono", "Auto": "auto"}.get(config.pixel_format, "color")
    channels = {"mono": 1, "color": 3}.get(color, 0)
    options = {key: getattr(profile, key) for key in
               ("cpu_fast_blackhat", "large_dark_mask", "reflection_damage", "rgb_stain", "rgb_stain_downsample", "fast_blackhat", "fused_fast_blackhat", "batch_ccl", "batch_component_masks",
                "gpu_evidence_crop", "gpu_geometry", "cpu_mono_before_upload",
                "cpu_mono_parallel", "cpu_mono_avx2", "profile",
                "profile_ccl", "max_evidence_images", "save_full_frame_on_evidence_limit", "skip_on_fallback")}
    trial_recipe = config.recipe
    if defect_type:
        trial_recipe = trial_recipe.copy(update={name: name == defect_type for name in DEFECT_TYPES})
    transmitted = trial_recipe.damage and not profile.reflection_damage
    commands = {}
    for variant, values in variants.items():
        recipe = trial_recipe.copy(update=values.dict())
        validate_metric(recipe, *fov)
        current = reference_sample_directory(row["camera_number"]) / "mean/current.png"
        if recipe.color_stain and current.is_file():
            args = recipe_args(recipe.copy(update={"reference": ""}), virtual=True)
            args[-1] = str(current)
        else:
            args = recipe_args(recipe)
        commands[variant] = (recipe, args)
    if not replay_slots.acquire(blocking=False):
        raise HTTPException(429, "图片试检任务繁忙，请稍后重试")
    trial_id = uuid4().hex
    directory = DATA / "trials" / trial_id
    source = directory / "input"
    try:
        directory.mkdir()
        if source_trial_id is None:
            await write_upload(request, source)
        else:
            previous, original = trial_original_path(source_trial_id)
            if previous["camera_id"] != camera_id:
                raise HTTPException(422, "请选择原记录的相机再次检测")
            filename = previous["filename"]
            try:
                os.link(original, source)
            except FileNotFoundError as exc:
                raise HTTPException(404, "试检原图不存在") from exc
        observations = {}
        for variant, (recipe, args) in commands.items():
            target = directory / variant
            target.mkdir()
            try:
                result = await asyncio.to_thread(engine_command, [
                    "trial-replay", str(source), str(target), *args, *[str(value or 0) for value in fov],
                    *physical_args(recipe), str(recipe.stain_area_mm2), detection_options(recipe),
                    str(width), str(height), str(channels), config.pixel_format,
                    *([DEFECT_TYPES[defect_type]] if defect_type else []),
                    str(int(warmup)), str(repeats),
                ], 60 + repeats * 5, group, gpu=profile.detection_backend == "gpu",
                    detection_options=options, transmitted=transmitted)
            except HTTPException as exc:
                if defect_type and exc.status_code == 422 and exc.detail in (
                    "Invalid command or engine built without MVS", "Engine command failed"
                ):
                    raise HTTPException(409, f"请更新并重启采集组 {group} 的 C++ 进程以查看试检中间图") from exc
                if exc.status_code == 422 and exc.detail == "不支持该引擎命令":
                    raise HTTPException(409, f"请更新并重启采集组 {group} 的 C++ 进程以使用单图试检") from exc
                raise
            samples = result.get("algorithm_samples_ms", [])
            if samples and len(samples) == repeats:
                result["algorithm_mean_ms"] = sum(samples) / repeats
                result["algorithm_p95_ms"] = sorted(samples)[(95 * repeats + 99) // 100 - 1]
            elif result["verdict"] != "INCOMPLETE":
                raise HTTPException(409, f"请先更新采集组 {group} 以支持重复试检")
            base = f"/api/detection-trials/{trial_id}/{variant}"
            for index, defect in enumerate(result["defects"]):
                defect["image"] = f"{base}/image/{index}" if defect.get("image") else None
                defect.pop("original_image", None)
            if result.get("full_frame_image"):
                result["full_frame_image"] = f"{base}/full-frame"
            if defect_type:
                result["stages"] = [{"stage": stage, "image": f"{base}/stage/{stage}"}
                                    for stage in result.get("stages", []) if stage in TRIAL_IMAGE_STAGES]
            observations[variant] = {**result, "recipe": recipe.dict(), "preview": f"{base}/preview"}
        filename = reference_filename(filename)
        if filename in ("", ".", ".."):
            filename = "upload"
        stored_name = filename if len(os.fsencode(filename)) <= 255 else "upload"
        original_dir = directory / "original"
        original_dir.mkdir()
        source.rename(original_dir / stored_name)
        trial = {"id": trial_id, "camera_id": camera_id, "camera_name": config.name, "filename": filename,
                 "defect_type": defect_type, "warmup": warmup, "repeats": repeats, "transmitted": transmitted,
                 "original_file": stored_name,
                 "camera_revision": row["revision"], "layout_id": layout["id"] if layout else None,
                 "group": group, "requested_backend": profile.detection_backend, "detection_options": options,
                 "fov_mm": list(fov), "results": observations}
        with closing(connect_db()) as db, db:
            created = db.execute("""INSERT INTO detection_trials VALUES (
                ?, strftime('%Y-%m-%dT%H:%M:%f+00:00','now'), ?) RETURNING created_at""",
                                 (trial_id, json.dumps(trial))).fetchone()[0]
            trial["response_ms"] = (time.perf_counter() - started) * 1000
            db.execute("UPDATE detection_trials SET result=json_set(result, '$.response_ms', ?) WHERE id=?",
                       (trial["response_ms"], trial_id))
        return {**trial, "created_at": created}
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    finally:
        replay_slots.release()


@app.get("/api/detection-trials")
def detection_trial_history(camera_id: str | None = None, page: int = Query(1, ge=1),
                            page_size: int = Query(30, ge=1, le=100)):
    where = "WHERE json_extract(result, '$.camera_id') = ?" if camera_id is not None else ""
    values = (camera_id,) if camera_id is not None else ()
    with closing(connect_db()) as db:
        db.execute("BEGIN")
        total = db.execute(f"SELECT COUNT(*) FROM detection_trials {where}", values).fetchone()[0]
        pages = max(1, (total + page_size - 1) // page_size)
        page = min(page, pages)
        rows = db.execute(f"""SELECT id, created_at, json_extract(result, '$.camera_name') AS camera_name,
                                     json_extract(result, '$.filename') AS filename,
                                     json_extract(result, '$.defect_type') AS trial_project,
                                     json_extract(result, '$.requested_backend') AS requested_backend,
                                     json_extract(result, '$.original_file') IS NOT NULL AS has_original,
                                     json_extract(result, '$.results.current.verdict') AS verdict,
                                     json_extract(result, '$.response_ms') AS response_ms,
                                     json_extract(result, '$.results.current.algorithm_mean_ms') AS algorithm_mean_ms,
                                     json_extract(result, '$.results.current.algorithm_p95_ms') AS algorithm_p95_ms,
                                     json_extract(result, '$.results.current.elapsed_ms') AS elapsed_ms,
                                     json_extract(result, '$.results.current.detection_backend') AS detection_backend,
                                     json_extract(result, '$.results.current.cuda_fallback') AS cuda_fallback,
                                     json_array_length(result, '$.results.current.defects') AS defect_count,
                                     (SELECT json_group_array(DISTINCT json_extract(defect.value, '$.type'))
                                      FROM json_each(result, '$.results.current.defects') AS defect
                                      WHERE json_type(defect.value, '$.type') = 'text') AS defect_types
                              FROM detection_trials {where}
                              ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?""",
                          (*values, page_size, (page - 1) * page_size))
        items = [{**dict(row), "defect_types": json.loads(row["defect_types"])} for row in rows]
        return {"items": items, "total": total, "page": page, "pages": pages}


def remove_detection_trials(where: str, value: str, require_match: bool = False):
    removed = []
    try:
        with closing(connect_db()) as db, db:
            rows = db.execute(f"DELETE FROM detection_trials WHERE {where} RETURNING id", (value,)).fetchall()
            if require_match and not rows:
                raise HTTPException(404, "试检记录不存在")
            for row in rows:
                if not re.fullmatch(r"[0-9a-f]{32}", row["id"]):
                    continue
                directory = DATA / "trials" / row["id"]
                target = directory.with_name(f".deleted-{uuid4().hex}")
                try:
                    directory.rename(target)
                except FileNotFoundError:
                    continue
                removed.append((directory, target))
    except BaseException:
        for directory, target in reversed(removed):
            target.rename(directory)
        raise
    for _, target in removed:
        shutil.rmtree(target, ignore_errors=True)
    return len(rows)


@app.delete("/api/detection-trials")
def delete_camera_detection_trials(camera_id: str = Query(..., min_length=1)):
    return {"deleted": remove_detection_trials("json_extract(result, '$.camera_id') = ?", camera_id)}


@app.delete("/api/detection-trials/{trial_id}", status_code=204)
def delete_detection_trial(trial_id: str):
    if not re.fullmatch(r"[0-9a-f]{32}", trial_id):
        raise HTTPException(404, "试检记录不存在")
    remove_detection_trials("id = ?", trial_id, require_match=True)
    return Response(status_code=204)


@app.get("/api/detection-trials/{trial_id}")
def saved_detection_trial(trial_id: str):
    with closing(connect_db()) as db:
        row = db.execute("SELECT * FROM detection_trials WHERE id=?", (trial_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "试检记录不存在")
    return {**json.loads(row["result"]), "created_at": row["created_at"]}


def trial_original_path(trial_id: str):
    if not re.fullmatch(r"[0-9a-f]{32}", trial_id):
        raise HTTPException(404, "试检原图不存在")
    trial = saved_detection_trial(trial_id)
    stored_name = trial.get("original_file")
    if not stored_name:
        raise HTTPException(404, "这条试检记录未保留原图")
    path = DATA / "trials" / trial_id / "original" / stored_name
    if not path.is_file():
        raise HTTPException(404, "试检原图不存在")
    return trial, path


@app.get("/api/detection-trials/{trial_id}/original")
def detection_trial_original(trial_id: str):
    trial, path = trial_original_path(trial_id)
    return FileResponse(path, filename=trial["filename"], media_type="application/octet-stream")


@app.get("/api/detection-trials/{trial_id}/{variant}/full-frame")
def detection_trial_full_frame(trial_id: str, variant: Literal["saved", "current"]):
    trial = saved_detection_trial(trial_id)
    observation = trial.get("results", {}).get(variant)
    filename = observation.get("full_frame_image") if observation else None
    if not filename or not re.fullmatch(r"/api/detection-trials/[0-9a-f]{32}/(?:saved|current)/full-frame", filename):
        raise HTTPException(404, "整帧检测图不存在")
    path = DATA / "trials" / trial_id / variant / f"1-full-frame.jpg"
    if not path.is_file():
        raise HTTPException(404, "整帧检测图不存在")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/detection-trials/{trial_id}/{variant}/stage/{stage}")
def detection_trial_stage(trial_id: str, variant: Literal["saved", "current"], stage: str):
    if stage not in TRIAL_IMAGE_STAGES:
        raise HTTPException(404, "试检中间图不存在")
    trial = saved_detection_trial(trial_id)
    observation = trial["results"].get(variant, {})
    if not any(item["stage"] == stage for item in observation.get("stages", [])):
        raise HTTPException(404, "试检中间图不存在")
    path = DATA / "trials" / trial_id / variant / f"stage-{stage}.png"
    if not path.is_file():
        raise HTTPException(404, "试检中间图不存在")
    return FileResponse(path, media_type="image/png")


@app.get("/api/detection-trials/{trial_id}/{variant}/preview")
@app.get("/api/detection-trials/{trial_id}/{variant}/image/{defect_index}")
def detection_trial_image(trial_id: str, variant: Literal["saved", "current"], defect_index: int | None = None):
    trial = saved_detection_trial(trial_id)
    if variant not in trial["results"]:
        raise HTTPException(404, "试检图像不存在")
    if defect_index is None:
        name = "preview.jpg"
    else:
        defects = trial["results"][variant]["defects"]
        if not 0 <= defect_index < len(defects) or not defects[defect_index].get("image"):
            raise HTTPException(404, "试检图像不存在")
        name = f"1-{defect_index}.jpg"
    path = DATA / "trials" / trial_id / variant / name
    if not path.is_file():
        raise HTTPException(404, "试检图像不存在")
    return FileResponse(path, media_type="image/jpeg")


def result_filter(camera_id, verdict, start_date="", end_date="", batch=""):
    terms, values = [], []
    if camera_id:
        terms.append("camera_id = ?")
        values.append(camera_id)
    if verdict:
        terms.append("verdict = ?")
        values.append(verdict)
    for date_value, operator, boundary in (
        (start_date, ">=", " 00:00:00"), (end_date, "<", " 00:00:00"),
    ):
        if date_value:
            try:
                parsed = datetime.strptime(date_value, "%Y-%m-%d").date()
            except ValueError as exc:
                raise HTTPException(422, "检测日期格式无效") from exc
            if date_value != parsed.isoformat():
                raise HTTPException(422, "检测日期格式无效")
            terms.append(f"created_at {operator} ?")
            values.append(date_value + boundary if operator == ">=" else
                          (parsed + timedelta(days=1)).isoformat() + boundary)
    if batch:
        terms.append("coalesce(json_extract(result, '$.batch_number'), json_extract(result, '$.mvs_batch')) = ?")
        values.append(batch)
    return terms, values


@app.get("/api/results")
def results(camera_id: str = "", verdict: Literal["", "OK", "NG", "INCOMPLETE"] = "",
            before: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=100),
            start_date: str = "", end_date: str = "", batch: str = ""):
    terms, values = result_filter(camera_id, verdict, start_date, end_date, batch)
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
                through: int | None = Query(None, ge=0), include_total: bool = True,
                start_date: str = "", end_date: str = "", batch: str = ""):
    terms, values = result_filter(camera_id, verdict, start_date, end_date, batch)
    with closing(connect_db()) as db, db:
        db.execute("BEGIN")
        if through is None:
            through = db.execute("SELECT last_id FROM result_sequence WHERE id=1").fetchone()[0]
        terms.append("id <= ?")
        values.append(through)
        where = " WHERE " + " AND ".join(terms)
        if not include_total:
            rows = db.execute(f"SELECT {RESULT_FIELDS} FROM inspections{where} ORDER BY id DESC LIMIT ? OFFSET ?",
                              (*values, limit + 1, (page - 1) * limit)).fetchall()
            return {"items": [result_row(row) for row in rows[:limit]], "page": page, "through": through,
                    "has_next": len(rows) > limit}
        if camera_id or verdict or start_date or end_date or batch:
            total = db.execute(f"SELECT count(*) FROM inspections{where}", values).fetchone()[0]
        else:
            # SQLite can count the narrowest index without reading result payloads.
            total = db.execute("SELECT count(*) FROM inspections").fetchone()[0]
            newer = db.execute("SELECT count(*) FROM inspections WHERE id > ?", (through,)).fetchone()[0]
            total -= newer
        pages = max(1, (total + limit - 1) // limit)
        page = min(page, pages)
        rows = db.execute(f"SELECT {RESULT_FIELDS} FROM inspections{where} ORDER BY id DESC LIMIT ? OFFSET ?",
                          (*values, limit, (page - 1) * limit))
        return {"items": [result_row(row) for row in rows], "page": page, "pages": pages,
                "total": total, "through": through}


cleanup_lock = threading.Lock()


def cleanup_write_transaction(db, stop):
    for attempt in range(12):
        if stop.is_set():
            return False
        try:
            db.execute("BEGIN IMMEDIATE")
            return True
        except sqlite3.OperationalError as error:
            code = getattr(error, "sqlite_errorcode", 0) & 0xff
            if code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or attempt == 11:
                raise
            if stop.wait(0.25):
                return False


def cleanup_evidence(stop):
    with cleanup_lock:
        after = 0
        while not stop.is_set():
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
                if re.fullmatch(r"[0-9a-f]{32}", run_id) and re.fullmatch(
                    r"[0-9]+(?:(?:-[0-9]+)?(?:-original)?\.jpg|-full-frame\.jpg|-(?:ng|ok)-original\.(?:png|jpg))", name
                ):
                    try:
                        (DATA / "runs" / run_id / name).unlink(missing_ok=True)
                    except OSError:
                        LOG.exception("Cannot remove evidence %s/%s", run_id, name)
                        continue
                done.append((after,))
            with closing(connect_db(timeout=0.5)) as db, db:
                if not cleanup_write_transaction(db, stop):
                    return
                db.executemany("DELETE FROM evidence_cleanup WHERE rowid=?", done)


def clear_result_batch(db, scope, after, through, stop):
    with db:
        if not cleanup_write_transaction(db, stop):
            return None, 0
        ids = db.execute("""
            SELECT id FROM inspections WHERE id > ? AND id <= ? ORDER BY id LIMIT 250
        """, (after, through)).fetchall()
        if not ids:
            return None, 0
        end = ids[-1]["id"]
        condition = "inspections.id > ? AND inspections.id <= ?"
        if scope == "mvs":
            condition += " AND json_extract(inspections.result, '$.mvs_batch') IS NOT NULL"
        bounds = (after, end)
        for source, image in (
            ("inspections", "json_extract(result, '$.evidence')"),
            ("inspections", "json_extract(result, '$.full_frame_image')"),
            ("inspections", "json_extract(result, '$.ok_original_image')"),
            ("inspections", "json_extract(result, '$.ng_original_image')"),
            ("inspections, json_each(inspections.result, '$.defects') AS defect",
             "json_extract(defect.value, '$.image')"),
            ("inspections, json_each(inspections.result, '$.defects') AS defect",
             "json_extract(defect.value, '$.original_image')"),
        ):
            db.execute(f"""
                INSERT OR IGNORE INTO evidence_cleanup
                SELECT run_id, {image} FROM {source}
                WHERE {condition} AND {image} <> ''
            """, bounds)
        deleted = db.execute(f"DELETE FROM inspections WHERE {condition}", bounds).rowcount
        return end, deleted


def run_result_cleanup(job, stop):
    try:
        with closing(connect_db(timeout=0.5)) as db:
            through = db.execute("SELECT COALESCE(MAX(id), 0) FROM inspections").fetchone()[0]
            after = 0
            while not stop.is_set():
                after, deleted = clear_result_batch(db, job["scope"], after, through, stop)
                job["deleted"] += deleted
                if after is None or stop.wait(0.05):
                    break
        cleanup_evidence(stop)
        job["status"] = "interrupted" if stop.is_set() else "completed"
    except Exception:
        LOG.exception("Cannot clear inspection history")
        job["status"] = "failed"


@app.delete("/api/results", status_code=202)
async def clear_results(request: Request, confirm: bool = False, scope: Literal["all", "mvs"] = "all"):
    if not confirm:
        raise HTTPException(400, "需要确认清除历史记录")
    state = request.app.state
    if state.result_cleanup_task is not None and not state.result_cleanup_task.done():
        if state.result_cleanup["scope"] != scope:
            raise HTTPException(409, "正在清除另一范围的检测记录")
        return dict(state.result_cleanup)
    job = {"id": uuid4().hex, "scope": scope, "status": "running", "deleted": 0}
    state.result_cleanup = job
    state.result_cleanup_task = asyncio.create_task(asyncio.to_thread(run_result_cleanup, job, state.stop_cleanup))
    return dict(job)


@app.get("/api/results/cleanup/{job_id}")
async def result_cleanup_status(request: Request, job_id: str):
    job = request.app.state.result_cleanup
    if job is None or job["id"] != job_id:
        raise HTTPException(404, "清理任务已失效，请刷新检测历史")
    return dict(job)


stats_query_slot = threading.BoundedSemaphore(1)


@app.get("/api/stats")
def stats(camera_id: str = ""):
    if not stats_query_slot.acquire(blocking=False):
        raise HTTPException(503, "检测统计查询繁忙")
    try:
        return inspection_stats(camera_id)
    finally:
        stats_query_slot.release()


def inspection_stats(camera_id: str):
    terms, values = result_filter(camera_id, "")
    where = " WHERE " + " AND ".join(terms) if terms else ""
    counts = {"OK": 0, "NG": 0, "INCOMPLETE": 0}
    with closing(connect_db()) as db, db:
        db.execute("BEGIN")
        for row in db.execute(f"SELECT verdict, count(*) n FROM inspections{where} GROUP BY verdict", values):
            counts[row["verdict"]] = row["n"]
        # OK frames have no defects. Skip their large JSON payloads in the live summary.
        defect_where = " WHERE " + " AND ".join(["verdict IN ('NG', 'INCOMPLETE')", *terms])
        defects = dict(db.execute("""
            SELECT json_extract(item.value, '$.type'), count(*)
            FROM inspections, json_each(inspections.result, '$.defects') AS item
        """ + defect_where + " GROUP BY 1", values))
    return {"counts": counts, "defects": defects,
            "ng_rate": counts["NG"] / max(1, counts["OK"] + counts["NG"])}


def result_thumbnail(source):
    return Response(encode_thumbnail(source, (192, 128)), media_type="image/jpeg",
                    headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/results/{result_id}/image")
@app.get("/api/results/{result_id}/image/{defect_index}")
@app.get("/api/results/{result_id}/image/{defect_index}/{variant}")
def evidence(result_id: int, defect_index: int = 0, variant: Literal["marked", "original"] = "marked",
             thumbnail: bool = False):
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
            if thumbnail:
                return result_thumbnail(path)
            return FileResponse(path, media_type="image/jpeg")

    # Earlier rows only have an annotated full-frame file. Crop it when requested.
    legacy = result.get("evidence")
    if not original and legacy and re.fullmatch(r"[0-9]+\.jpg", legacy) and (directory / legacy).is_file():
        box = [str(defect[key]) for key in ("x", "y", "width", "height")]
        result = engine_command(["crop-evidence", str(directory / legacy), *box], 5)
        if result.get("binary_hex"):
            data = bytes.fromhex(result["binary_hex"])
            return result_thumbnail(BytesIO(data)) if thumbnail else Response(data, media_type="image/jpeg")
    raise HTTPException(404, "缺陷局部图不存在")


@app.get("/api/results/{result_id}/full-frame-image")
def full_frame_evidence(result_id: int, thumbnail: bool = False):
    with closing(connect_db()) as db:
        row = db.execute("SELECT run_id, result FROM inspections WHERE id=?", (result_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "整帧检测图不存在")
    filename = json.loads(row["result"]).get("full_frame_image")
    if not filename or not re.fullmatch(r"[0-9]+-full-frame\.jpg", filename):
        raise HTTPException(404, "整帧检测图不存在")
    path = DATA / "runs" / row["run_id"] / filename
    if not path.is_file():
        raise HTTPException(404, "整帧检测图不存在")
    return result_thumbnail(path) if thumbnail else FileResponse(path, media_type="image/jpeg")


@app.get("/api/results/{result_id}/ok-original")
def ok_original_image(result_id: int, download: bool = False, thumbnail: bool = False):
    return frame_original_response(result_id, "OK", download, thumbnail)


@app.get("/api/results/{result_id}/ng-original")
def ng_original_image(result_id: int, download: bool = False, thumbnail: bool = False):
    return frame_original_response(result_id, "NG", download, thumbnail)


def frame_original_response(result_id, verdict, download, thumbnail):
    with closing(connect_db()) as db:
        row = db.execute("""
            SELECT run_id, json_extract(result, ?) AS filename
            FROM inspections WHERE id=? AND verdict=?
        """, (f"$.{verdict.lower()}_original_image", result_id, verdict)).fetchone()
    if row is None or not re.fullmatch(rf"[0-9]+-{verdict.lower()}-original\.(?:png|jpg)", row["filename"] or ""):
        raise HTTPException(404, f"{verdict} 原图不存在")
    path = DATA / "runs" / row["run_id"] / row["filename"]
    if not path.is_file():
        raise HTTPException(404, f"{verdict} 原图不存在")
    if thumbnail and not download:
        return result_thumbnail(path)
    return FileResponse(path, media_type="image/png" if path.suffix == ".png" else "image/jpeg", filename=path.name,
                        content_disposition_type="attachment" if download else "inline")


@app.get("/api/samples")
def simulation_samples():
    return sorted((entry.name for entry in TISSUE_SAMPLE.parent.iterdir() if is_simulation_sample(entry)),
                  key=lambda name: (name.casefold(), name))


def simulation_sample_path(filename):
    if filename != Path(filename).name or not is_simulation_sample(TISSUE_SAMPLE.parent / filename):
        raise HTTPException(404, "模拟样例图片不存在")
    return TISSUE_SAMPLE.parent / filename


@app.get("/api/samples/files/{filename}")
def simulation_sample_info(filename: str):
    path = simulation_sample_path(filename)
    return {**reference_image_info(path), "path": str(path)}


@app.get("/api/samples/files/{filename}/image")
def simulation_sample_image(filename: str, download: bool = False):
    path = simulation_sample_path(filename)
    return serve_image_file(path, download)


@app.get("/api/samples/white-tissue", include_in_schema=False)
def tissue_sample():
    return FileResponse(TISSUE_SAMPLE, media_type="image/png")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "web/index.html")


@app.get("/workbench-logo.png", include_in_schema=False)
def workbench_logo():
    return FileResponse(ROOT / "web/workbench-logo.png", media_type="image/png")


@app.get("/ui-controls.js", include_in_schema=False)
def workbench_ui_controls():
    return FileResponse(ROOT / "web/ui-controls.js", media_type="text/javascript")
