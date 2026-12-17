"""Web controls for the locally deployed inspection services."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
import fcntl
import json
import sqlite3
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from .collector_groups import current_deployment, parse_groups
from .service_metrics import collector_series
from .service_process import find_service, option
from .worker_socket import worker_socket


class DeploymentSettings(BaseModel):
    layout_id: str
    gpu: str | None = None
    inherit_gpu: bool = True
    interfaces: list[str] = []
    resume: bool = False


def service_router(root: Path, data: Path, read_group_status, metrics, list_interfaces) -> APIRouter:
    router = APIRouter(prefix="/api/services")
    web_lock = threading.Lock()
    web_action = None
    ctl = str(root / "ctl.sh")
    env = {**os.environ, "INSPECTION_DATA": str(data), "PYTHON": sys.executable}
    public_port = os.getenv("INSPECTION_PUBLIC_PORT")

    def request_port(request):
        return int(public_port) if public_port else request.scope.get("server", ("", 8100))[1]

    def require_control_header(request):
        if request.headers.get("x-inspection-action") != "service":
            raise HTTPException(403, "请从服务管理页面发起操作")

    def process(port=None, socket=None):
        try:
            return find_service(root, port=port, socket=socket)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("")
    def service_status(request: Request):
        deployment = current_deployment(data)
        layout_id, layout_name, listed_groups, groups = deployment

        def describe(group):
            socket = worker_socket(data, group, layout_id)
            config = groups.get(group)
            if config is None:
                return {"group": group, "state": "undeployed", "pid": None,
                        "active_cameras": None, "deployment": None, "error": "", **metrics.usage(None)}
            proc, _ = process(socket=socket)
            snapshot, error = read_group_status(group, deployment)
            managed = socket.with_suffix(".systemd").exists()
            pid = snapshot.get("pid") if snapshot else int(proc.name) if proc else None
            return {"group": group, "pid": pid, **metrics.usage(pid),
                    "state": "running" if snapshot else "unresponsive" if proc or managed else "stopped",
                    "deployment": asdict(config),
                    "active_cameras": sum(bool(job.get("active")) for job in snapshot["jobs"]) if snapshot else None,
                    "error": error if (proc or managed) and not snapshot else ""}
        with ThreadPoolExecutor(max_workers=12) as executor:
            collectors = list(executor.map(describe, listed_groups))
        port = request_port(request)
        proc, args = process(port=port)
        return {"web": {"pid": os.getpid(), "port": port, "state": "running", **metrics.usage(os.getpid()),
                        "managed": bool(proc and int(proc.name) == os.getpid())}, "collectors": collectors,
                "layout_id": layout_id, "layout_name": layout_name}

    @router.get("/history")
    def history(period: Literal["1h", "8h", "24h", "7d"] = "1h", group: int | None = None,
                layout_id: str = ""):
        if group is None:
            return metrics.history("web", period)
        current, _, groups, _ = current_deployment(data)
        if current != layout_id or group not in groups:
            raise HTTPException(409, "当前布局已变化，请刷新服务管理页面")
        return metrics.history(collector_series(layout_id, group), period)

    @router.get("/deployment-options")
    def deployment_options(layout_id: str):
        current, _, _, _ = current_deployment(data)
        if current != layout_id:
            raise HTTPException(409, "当前布局已变化，请刷新服务管理页面")
        gpus = []
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"],
                capture_output=True, text=True, check=True, timeout=5)
            for line in result.stdout.splitlines():
                uuid, separator, name = line.partition(",")
                if separator and uuid.strip().startswith("GPU-"):
                    gpus.append({"uuid": uuid.strip(), "name": name.strip()})
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            interfaces = list_interfaces()
        except HTTPException:
            interfaces = []
        return {"gpus": gpus, "interfaces": interfaces}

    @router.put("/collectors/{group}/deployment")
    def save_deployment(group: int, settings: DeploymentSettings, request: Request):
        require_control_header(request)
        directory = worker_socket(data).parent
        directory.mkdir(mode=0o700, exist_ok=True)
        with (directory / "control.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            layout_id, _, listed, groups = current_deployment(data)
            if not layout_id or settings.layout_id != layout_id or group not in listed:
                raise HTTPException(409, "当前布局已变化，请刷新服务管理页面")
            socket = worker_socket(data, group, layout_id)
            proc, _ = process(socket=socket)
            if proc or socket.with_suffix(".systemd").exists():
                raise HTTPException(409, "请先停止该组进程再修改部署")
            other_groups = {str(number): {"gpu": config.gpu, "interfaces": list(config.interfaces),
                                          "resume": config.resume, "inherit_gpu": config.inherit_gpu}
                            for number, config in groups.items() if number != group}
            other_groups[str(group)] = {"gpu": None if settings.inherit_gpu else settings.gpu,
                                        "interfaces": settings.interfaces,
                                        "resume": settings.resume, "inherit_gpu": settings.inherit_gpu}
            try:
                config = parse_groups(other_groups)[group]
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            with closing(sqlite3.connect(data / "inspection.sqlite3")) as db, db:
                db.execute("INSERT OR REPLACE INTO layout_collector_deployments VALUES(?,?,?)",
                           (layout_id, group, json.dumps(asdict(config))))
            return {"deployment": asdict(config)}

    @router.post("/collectors/{group}/{action}")
    def control_collector(group: int, action: Literal["start", "stop", "restart"], request: Request, layout_id: str = ""):
        require_control_header(request)
        current, _, _, groups = current_deployment(data)
        if current != layout_id:
            raise HTTPException(409, "当前布局已变化，请刷新服务管理页面")
        if group not in groups:
            raise HTTPException(404, f"当前布局未部署采集组 {group}")
        try:
            result = subprocess.run([ctl, f"collector-{action}", str(group)], cwd=root,
                                    env={**env, "INSPECTION_EXPECT_LAYOUT": layout_id},
                                    capture_output=True, text=True, timeout=50)
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(504, "服务操作等待超时，请刷新状态确认") from exc
        except OSError as exc:
            raise HTTPException(503, f"无法调用服务控制脚本：{exc}") from exc
        if result.returncode:
            raise HTTPException(409, (result.stderr or result.stdout).strip()[-1500:])
        return {"message": result.stdout.strip() or f"已停止采集组 {group} 的进程"}

    @router.post("/web/{action}", status_code=202)
    def control_web(action: Literal["restart", "stop"], request: Request):
        nonlocal web_action
        require_control_header(request)
        port = request_port(request)
        proc, args = process(port=port)
        if proc is None or int(proc.name) != os.getpid():
            raise HTTPException(409, "当前 Web 未通过项目启动命令运行，页面无法控制该进程")
        child_env = {**env, "PORT": str(port), "HOST": option(args, "--host", "127.0.0.1")}
        with web_lock:
            if web_action and web_action.poll() is None:
                raise HTTPException(409, "Web 服务操作正在执行")
            try:
                with (data / "service-management.log").open("ab") as log:
                    # Let the current Web process send the acknowledgement before ctl stops it.
                    code = "import os,sys,time; time.sleep(0.5); os.execv(sys.argv[1],sys.argv[1:])"
                    web_action = subprocess.Popen([sys.executable, "-c", code, ctl, action], cwd=root,
                                                  env=child_env, stdin=subprocess.DEVNULL, stdout=log,
                                                  stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as exc:
                raise HTTPException(503, f"无法提交 Web 服务操作：{exc}") from exc
        return {"wait_seconds": 5}

    return router
