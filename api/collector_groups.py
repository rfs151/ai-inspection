"""Deployment configuration shared by the collector launcher and Web."""
import json
import os
from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class CollectorGroup:
    gpu: str | None = None
    interfaces: tuple[str, ...] = ()
    resume: bool = False
    inherit_gpu: bool = True


def load_groups(data: Path, env=None) -> dict[int, CollectorGroup]:
    env = os.environ if env is None else env
    path = Path(env.get("INSPECTION_COLLECTOR_GROUPS") or data / "collector-groups.json")
    if not path.is_file() and "INSPECTION_COLLECTOR_GROUPS" not in env:
        return {1: CollectorGroup(inherit_gpu=True)}
    try:
        config = json.loads(path.read_text())
        return parse_groups(config)
    except (OSError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"采集组配置 {path} 无效：{exc}") from exc


def parse_groups(config):
    groups = {}
    assigned_gpus, assigned_interfaces = set(), set()
    for key, value in config.items():
        group = int(key)
        if not 1 <= group <= 99 or str(group) != key or not isinstance(value, dict):
            raise ValueError("组号须为 1–99")
        if value.keys() - {"gpu", "interfaces", "resume", "inherit_gpu"}:
            raise ValueError(f"组 {group} 存在未知配置项")
        gpu, interfaces, resume = value.get("gpu"), value.get("interfaces", []), value.get("resume", False)
        inherit_gpu = value.get("inherit_gpu", True)
        if gpu is not None and (not isinstance(gpu, str) or not re.fullmatch(
                r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu)):
            raise ValueError(f"组 {group} 的 gpu 须为 GPU UUID 或 null（CPU）")
        if (not isinstance(interfaces, list) or
                any(not isinstance(item, str) or not item.strip() for item in interfaces) or
                len(interfaces) != len(set(interfaces))):
            raise ValueError(f"组 {group} 的 interfaces 须为互不重复的采集卡接口标识")
        if type(resume) is not bool:
            raise ValueError(f"组 {group} 的 resume 须为布尔值")
        if type(inherit_gpu) is not bool:
            raise ValueError(f"组 {group} 的 inherit_gpu 须为布尔值")
        if (gpu and gpu.lower() in assigned_gpus) or assigned_interfaces.intersection(interfaces):
            raise ValueError(f"组 {group} 的 GPU 或采集卡接口重复分配")
        if gpu:
            assigned_gpus.add(gpu.lower())
        assigned_interfaces.update(interfaces)
        groups[group] = CollectorGroup(gpu, tuple(interfaces), resume, inherit_gpu)
    if not groups:
        raise ValueError("至少配置一个采集组")
    return dict(sorted(groups.items()))


def has_group_config(data: Path, env=None) -> bool:
    env = os.environ if env is None else env
    return "INSPECTION_COLLECTOR_GROUPS" in env or (data / "collector-groups.json").is_file()


def selected_layout(db):
    return db.execute("SELECT id, name, parameters FROM camera_layouts WHERE selected=1").fetchone()


def layout_groups(layout):
    return sorted(set(json.loads(layout["parameters"]).get("capture_groups", {}).values())) if layout else []


def current_deployment(data, env=None):
    """Resolve the currently selected layout and its saved deployments."""
    from contextlib import closing
    import sqlite3
    path = data / "inspection.sqlite3"
    if path.is_file():
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "camera_layouts" in tables and (layout := selected_layout(db)):
                rows = db.execute("SELECT group_id, config FROM layout_collector_deployments WHERE layout_id=?",
                                  (layout["id"],)) if "layout_collector_deployments" in tables else []
                listed = layout_groups(layout)
                groups = {group: CollectorGroup(**json.loads(config)) for group, config in rows if group in listed}
                return layout["id"], layout["name"], listed, groups
            if "collector_layout_migration" in tables and db.execute(
                    "SELECT 1 FROM collector_layout_migration WHERE id=1").fetchone():
                return "", None, [1], {1: CollectorGroup(inherit_gpu=True)}
    groups = load_groups(data, env)
    return "", None, list(groups), groups


def migrate_layout_collectors(db, data, default_profile):
    layout = selected_layout(db)
    if not layout or db.execute("SELECT 1 FROM collector_layout_migration WHERE id=1").fetchone():
        return
    from dataclasses import asdict
    layout_id = layout["id"]
    groups = load_groups(data)
    default = db.execute("SELECT config FROM collector_settings WHERE id=1").fetchone()
    for group in layout_groups(layout):
        saved = db.execute("SELECT config FROM collector_group_settings WHERE group_id=?", (group,)).fetchone()
        db.execute("INSERT OR IGNORE INTO layout_collector_settings VALUES(?,?,?)",
                   (layout_id, group, (saved or default)[0] if saved or default else default_profile))
        if group in groups:
            db.execute("INSERT OR IGNORE INTO layout_collector_deployments VALUES(?,?,?)",
                       (layout_id, group, json.dumps(asdict(groups[group]))))
    db.execute("INSERT OR IGNORE INTO collector_layout_migration VALUES(1,?)", (layout_id,))
