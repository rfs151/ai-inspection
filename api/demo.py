"""Geometry and result aggregation for the tissue production-line simulations."""
import math
from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, Field


PRODUCTION_COLOR_WIDTH = 8192


def mvs_color_height(width: int, production_height: int) -> int:
    """Target one fifth of the production color camera's pixels per frame."""
    return round(PRODUCTION_COLOR_WIDTH * production_height / (5 * width))


class DemoThreads(BaseModel):
    capture_threads: int = Field(default=1, ge=1, le=4)
    detect_threads: int = Field(default=1, ge=1, le=4)
    writer_threads: int = Field(default=1, ge=1, le=10)

    def counts(self):
        return self.capture_threads, self.detect_threads, self.writer_threads


class DemoConfig(DemoThreads):
    workcell: Literal[300, 3000] = 300
    layout_id: str | None = None
    profile: Literal["three", "seven"] = "three"
    speed_m_min: float = Field(default=15, gt=0, le=300)
    height: int = Field(default=2048, ge=256, le=4096)
    overlap_mm: float = Field(default=2, ge=0, le=20)
    overlap_percent: float = Field(default=10, ge=0, le=75)
    color_offset_mm: float = Field(default=300, ge=0, le=5000)
    fps_mono: float = Field(default=0, ge=0, le=500)
    fps_color: float = Field(default=0, ge=0, le=500)
    detect_delay_ms: int = Field(default=0, ge=0, le=2000)
    write_delay_ms: int = Field(default=0, ge=0, le=2000)
    drop_every: int = Field(default=0, ge=0, le=10000)


    def __init__(self, **values):
        if values.get("workcell") == 3000:
            defaults = dict(profile="seven", speed_m_min=150, overlap_mm=20, overlap_percent=0)
            values = {**defaults, **values}
        super().__init__(**values)


def plan(cfg):
    speed = cfg.speed_m_min * 1000 / 60
    production = cfg.workcell == 3000
    counts = (2, 1) if cfg.profile == "three" else (4, 3)
    cameras = []
    for row, count in enumerate(counts, 1):
        color = row == 2
        design_rate = 20500 if color else 54000
        pitch_y = 2500 / design_rate if production else (.122 if color else .047)
        height_mm = cfg.height * pitch_y
        capture_hz = speed / pitch_y
        minimum = speed / (height_mm * (1 - cfg.overlap_percent / 100))
        manual = cfg.fps_color if color else cfg.fps_mono
        auto = minimum if production else math.ceil(minimum * 10) / 10
        fps = min(500 if production else 240, manual or auto)
        spacing = speed / fps
        panel = cfg.workcell / count
        overlap = cfg.overlap_mm / 2
        for i in range(count):
            start = i * panel - (overlap if i or (production and count > 1) else 0)
            end = (i + 1) * panel + (overlap if i + 1 < count or (production and count > 1) else 0)
            width = (PRODUCTION_COLOR_WIDTH if color else 16384) if production else math.ceil((end - start) / pitch_y)
            number = len(cameras) + 1
            frame_bytes = width * cfg.height * (3 if color else 1)
            cameras.append(dict(number=number, row=row, name=f"{'彩色' if color else '黑白'} {i + 1}",
                                x_mm=start, right_mm=end, fov_width_mm=end-start, fov_height_mm=height_mm,
                                offset_mm=cfg.color_offset_mm if color else 0,
                                width=width, height=cfg.height, pitch_um=(end-start)*1000/width,
                                fps=fps, min_fps=minimum, stride_mm=spacing,
                                gap_mm=max(0, spacing-height_mm), meets_target=fps >= minimum,
                                line_hz=capture_hz if production else None,
                                input_mb_s=frame_bytes*capture_hz/cfg.height/1e6,
                                mb_s=frame_bytes*fps/1e6,
                                exposure_limit_us=.5*pitch_y/speed*1e6))
    return dict(workcell=cfg.workcell, speed_mm_s=speed, cameras=cameras,
                mb_s=sum(c["mb_s"] for c in cameras),
                input_mb_s=sum(c["input_mb_s"] for c in cameras))


def roll_map(rows, cameras, merge=True, balance_defects=False, evidence_only=(), defect_window=None):
    events, gaps = [], []
    tracks = {c["number"]: [] for c in cameras}
    for result_id, result in rows:
        track = tracks.get(result["camera_number"])
        if track is None or "frame" not in result:
            continue
        if result_id not in evidence_only and result["verdict"] != "INCOMPLETE" and "roll_y_mm" in result:
            track.append(result)
        for index, defect in enumerate(result["defects"]):
            if "longitudinal_mm" in defect and defect["longitudinal_mm"] >= 0:
                if defect_window and not defect_window[0] <= defect["longitudinal_mm"] <= defect_window[1]:
                    continue
                events.append(dict(type=defect["type"], x=defect["cross_mm"], y=defect["longitudinal_mm"],
                                   camera_number=result["camera_number"], frame=result["frame"], id=result_id,
                                   crop_mm=defect.get("crop_mm"),
                                   image=f"/api/results/{result_id}/image/{index}" if defect.get("image") else None))
    merged = []
    for item in sorted(events, key=lambda event: event["y"]):
        matched = False
        for candidate in reversed(merged) if merge else ():
            # The simulator's known repeat pitch is 400 mm. Use 1 mm tolerance for quantization
            # in overlapping frames and cameras, including clipped contours.
            if item["y"] - candidate["y"] > 1:
                break
            if item["type"] == candidate["type"] and abs(item["x"] - candidate["x"]) <= 1:
                candidate["sources"].append(item)
                if balance_defects and candidate["image"] is None and item["image"] is not None:
                    candidate["image"] = item["image"]
                    candidate["crop_mm"] = item["crop_mm"]
                matched = True
                break
        if not matched:
            merged.append({**item, "sources": [item]})
    for camera in cameras:
        number = camera["number"]
        frames = sorted(tracks[number], key=lambda result: result["roll_y_mm"])
        end = None
        for frame in frames:
            start = frame["roll_y_mm"]
            if end is not None and start > max(0, end) + 1e-4:
                gaps.append(dict(camera_number=number, begin_mm=max(0, end), end_mm=start))
            end = start + camera["fov_height_mm"]
    defects = merged if defect_window else merged[-100:]
    if balance_defects and len(merged) > 100:
        counts = defaultdict(int)
        ranked = []
        for item in reversed(merged):
            key = item["camera_number"], item["type"]
            ranked.append((counts[key], item))
            counts[key] += 1
        ranked.sort(key=lambda entry: entry[0])
        defects = sorted((item for _, item in ranked[:100]), key=lambda item: item["y"])
    return {"defects": defects, "gaps": sorted(gaps, key=lambda gap: gap["end_mm"])[-100:]}
