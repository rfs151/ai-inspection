#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python=python3
if [[ -x .venv/bin/python ]]; then
  python=.venv/bin/python
fi
python="${PYTHON:-$python}"

command="${1:-start}"
if [[ "$command" == start || "$command" == daemon || "$command" == restart || "$command" == collector-start || "$command" == collector-restart ]]; then
  export HOST="${HOST:-0.0.0.0}"
  export INSPECTION_ENGINE="${INSPECTION_ENGINE:-$PWD/build/inspection_engine}"
  if [[ ! -x "$INSPECTION_ENGINE" ]]; then
    echo "检测引擎不存在或不可执行，请先运行 ./ctl.sh build：$INSPECTION_ENGINE" >&2
    exit 1
  fi
fi
if [[ "$command" == start || "$command" == daemon || "$command" == restart ]]; then
  if [[ ! -x build/inspection_web ]]; then
    echo "C++ Web 服务未编译，请先运行 ./ctl.sh build 或 ./ctl.sh build-cpu。" >&2
    exit 1
  fi
fi

case "$command" in
  build-window)
    cmake -S desktop -B build/desktop -DCMAKE_BUILD_TYPE=Release
    cmake --build build/desktop --parallel
    ;;
  window)
    if [[ ! -x build/desktop/inspection_window ]]; then
      echo "检测窗口未编译，请先运行 ./ctl.sh build-window。" >&2
      exit 1
    fi
    exec build/desktop/inspection_window "${PORT:-8100}" "${@:2}"
    ;;
  build|build-gpu|build-cpu)
    if [[ "$command" == build-cpu ]]; then
      build_dir=build/cpu
      options=(-DINSPECTION_WITH_OPENCV_CUDA=OFF)
    else
      build_dir=build/gpu
      options=(-DINSPECTION_WITH_OPENCV_CUDA=ON)
    fi
    options+=("-DMVS_ROOT=${MVS_ROOT:-/opt/MVS}")
    if [[ -z "${CUDACXX:-}" && -x /usr/local/cuda/bin/nvcc ]]; then
      export CUDACXX=/usr/local/cuda/bin/nvcc
    fi
    opencv_config="${OpenCV_DIR:-}"
    if [[ -z "$opencv_config" && -f build/opencv-cuda-sdk/lib/cmake/opencv4/OpenCVConfig.cmake && "$command" != build-cpu ]]; then
      opencv_config="$PWD/build/opencv-cuda-sdk/lib/cmake/opencv4"
    fi
    if [[ -n "$opencv_config" ]]; then
      options+=("-DOpenCV_DIR=$opencv_config")
    fi
    if [[ -n "${CMAKE_CUDA_ARCHITECTURES:-}" ]]; then
      options+=("-DCMAKE_CUDA_ARCHITECTURES=$CMAKE_CUDA_ARCHITECTURES")
    fi
    cmake -S . -B "$build_dir" -DCMAKE_BUILD_TYPE=Release "${options[@]}"
    cmake --build "$build_dir" --parallel
    cmake -E copy "$build_dir/inspection_engine" build/inspection_engine
    cmake -E copy "$build_dir/inspection_web" build/inspection_web
    ;;
  start|daemon|status|stop|restart|collector-start|collector-status|collector-stop|collector-restart)
    exec "$python" - "$command" "${2:-}" <<'PY'
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
import urllib.request

from api.service_process import collector_artifacts, find_service, option
from api.collector_groups import CollectorGroup, current_deployment, has_group_config
from api.worker_socket import WorkerConnection, layout_namespace, worker_socket


def stop_service(proc):
    try:
        fd = os.pidfd_open(int(proc.name))
    except ProcessLookupError:
        return
    try:
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        if not select.select([fd], [], [], 30)[0]:
            raise RuntimeError("服务未在 30 秒内完成关闭，请查看服务日志")
    except ProcessLookupError:
        pass
    finally:
        os.close(fd)
    print(f"服务已停止（PID {proc.name}）")


def data_directory(root, env):
    return Path(env.get("INSPECTION_DATA") or root / "data").resolve()


def web_args(interpreter, host, port):
    return [interpreter, "-m", "api.native_web", "--host", host, "--port", str(port)]


def start_background(root, port, host, interpreter, env):
    data = data_directory(root, env)
    data.mkdir(parents=True, exist_ok=True)
    log = data / "uvicorn.log"
    with log.open("ab") as output:
        service = subprocess.Popen(web_args(interpreter, host, port),
                                   cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)

    address = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    address = f"[{address}]" if ":" in address else address
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and service.poll() is None:
        try:
            with opener.open(f"http://{address}:{port}/api/health", timeout=0.5) as response:
                health = json.load(response)
                healthy = health.get("status") == "ok" and health.get("pid") == service.pid
            if healthy and service.poll() is None:
                print(f"服务已启动（PID {service.pid}，{host}:{port}），日志：{log}")
                return
        except (OSError, ValueError):
            pass
        time.sleep(0.2)
    if service.poll() is None:
        service.terminate()
    sys.exit(f"服务未能启动，请查看日志：{log}")


def collector_healthy(socket):
    connection = WorkerConnection(socket, timeout=0.5)
    try:
        connection.request("POST", "/rpc", '{"action":"health"}')
        with connection.getresponse() as response:
            return response.status == 200 and json.load(response).get("status") == "ok"
    except (OSError, ValueError, EOFError):
        return False
    finally:
        connection.close()


def manage_collector(root, interpreter, env, action, selected="", allow_partial=False):
    data = data_directory(root, env)
    socket_dir = worker_socket(data).parent
    socket_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (socket_dir / "control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        legacy, _ = find_service(root, socket=worker_socket(data))
        service_env = {**env, "INSPECTION_DATA": str(data)}
        service_env.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "67108864")
        if action in ("start", "restart"):
            subprocess.run([interpreter, "-c", "from api.app import initialize; initialize()"],
                           cwd=root, env=service_env, check=True)
        try:
            layout, _, layout_groups, groups = current_deployment(data, env)
            selected_group = int(selected) if selected else None
        except ValueError as exc:
            sys.exit(str(exc))
        if "INSPECTION_EXPECT_LAYOUT" in env and env["INSPECTION_EXPECT_LAYOUT"] != layout:
            sys.exit("当前布局已变化，请刷新服务管理页面")
        if selected_group is not None and selected_group not in groups:
            sys.exit(f"当前布局未部署采集组 {selected_group}")
        targets = [(layout, group, groups.get(group, CollectorGroup()))
                   for group in ([selected_group] if selected_group is not None else
                                 (list(groups) if action != "status" else layout_groups))]
        expected = {worker_socket(data, group, layout) for group in groups}
        stale = [socket for socket in collector_artifacts(data) if socket not in expected and
                 (socket.with_suffix(".systemd").exists() or find_service(root, socket=socket)[0])]
        if action in ("start", "restart") and (legacy or stale):
            sys.exit("其他布局或旧版采集进程仍在运行，请先执行 ./ctl.sh collector-stop")
        if action == "stop" and selected_group is None:
            if legacy:
                stop_service(legacy)
            for socket in stale:
                group = int(socket.stem.rsplit("-", 1)[1])
                scope = socket.stem.split("-group-")[0] if "-group-" in socket.stem else ""
                control_group(root, service_env, data, group, CollectorGroup(), "stop", socket, scope)
        errors = []
        for scope, group, config in targets:
            try:
                control_group(root, service_env, data, group, config, action,
                              worker_socket(data, group, scope), layout_namespace(scope))
            except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                errors.append(f"采集组 {group} · {exc}")
        if errors:
            message = "\n".join(errors)
            if not allow_partial or len(errors) == len(targets):
                sys.exit(message)
            print(message, file=sys.stderr)


def control_group(root, env, data, group, config, action, socket, scope):
    proc, _ = find_service(root, socket=socket)
    key = hashlib.sha256(os.fsencode(data)).hexdigest()[:12]
    unit = f"ai-inspection-{key}-{socket.stem}"
    unit_file = socket.with_suffix(".systemd")
    managed = unit_file.exists()
    if action == "status":
        if proc is None:
            print(f"采集组 {group} 未运行")
        else:
            state = "运行中" if collector_healthy(socket) else "未响应"
            print(f"采集组 {group} {state}（PID {proc.name}，GPU {config.gpu or '默认/CPU'}）")
        return
    if action in ("stop", "restart"):
        if managed:
            stop = subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True, text=True)
            if stop.returncode:
                state = subprocess.run(["systemctl", "--user", "show", "-p", "LoadState", "--value", unit],
                                       capture_output=True, text=True)
                if state.stdout.strip() != "not-found":
                    raise RuntimeError(stop.stderr.strip() or f"无法停止 systemd 服务 {unit}")
            unit_file.unlink()
        elif proc:
            stop_service(proc)
        socket.with_suffix(".jobs.json").unlink(missing_ok=True)
        if action == "stop":
            return
        proc = None
    if proc and collector_healthy(socket):
        print(f"采集组 {group} 已运行（PID {proc.name}）")
        return
    if proc:
        raise RuntimeError(f"现有进程未响应（PID {proc.name}）")
    if managed and action == "start":
        raise RuntimeError(f"systemd 已管理该组，恢复中或已退出，可查看日志或执行 ./ctl.sh collector-restart {group}")
    if action == "start" and env.get("INSPECTION_CLEAR_SAVED_JOBS") == "1":
        socket.with_suffix(".jobs.json").unlink(missing_ok=True)
    log = data / f"collector-{socket.stem}.log"
    child_env = {**env, "INSPECTION_COLLECTOR_GROUP": str(group),
                 "INSPECTION_RESUME_GROUP": str(int(config.resume))}
    if (scope or has_group_config(data, env)) and not config.inherit_gpu:
        child_env["CUDA_VISIBLE_DEVICES"] = config.gpu or ""
    args = [str(Path(env["INSPECTION_ENGINE"]).resolve()), "collector", str(socket), str(data)]
    if env.get("INSPECTION_GROUP_SUPERVISOR") == "systemd" or managed:
        settings = [f"--setenv={key}={value}" for key, value in child_env.items()
                    if key.startswith(("INSPECTION_", "MVCAM_", "MVSDK_", "CUDA_", "OPENCV_"))
                    or key in ("LD_LIBRARY_PATH", "PATH")]
        subprocess.run(["systemd-run", "--user", "--collect", "--unit", unit,
                        "--working-directory", str(root), "--property=Restart=on-failure",
                        "--property=RestartSec=3s", "--property=TimeoutStopSec=30s",
                        f"--property=StandardOutput=append:{log}", f"--property=StandardError=append:{log}",
                        *settings, *args], check=True)
        unit_file.touch()
        service = None
    else:
        with log.open("ab") as output:
            service = subprocess.Popen(args, cwd=root, env=child_env, stdin=subprocess.DEVNULL,
                                       stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and (service is None or service.poll() is None):
        if collector_healthy(socket):
            print(f"采集组 {group} 已启动，日志 {log}")
            return
        time.sleep(0.2)
    if service and service.poll() is None:
        service.terminate()
        try:
            service.wait(timeout=5)
        except subprocess.TimeoutExpired:
            service.kill()
            service.wait()
    raise RuntimeError(f"未能启动，请查看 {log}")


root = Path.cwd()
command = sys.argv[1]
if command.startswith("collector-"):
    manage_collector(root, sys.executable, os.environ, command.removeprefix("collector-"), sys.argv[2])
    sys.exit(0)
port_value = os.getenv("PORT") or "8100"
if not port_value.isdecimal() or not 1 <= int(port_value) <= 65535:
    sys.exit("PORT 必须是 1–65535")
port = int(port_value)
if command == "status":
    proc, args = find_service(root, port=port)
    if proc is None:
        print(f"端口 {port} 的项目服务未运行")
        sys.exit(1)
    host = option(args, "--host", "127.0.0.1")
    print(f"服务正在运行（PID {proc.name}，主机 {host}，端口 {port}）")
    sys.exit(0)

runtime = root / "data"
runtime.mkdir(exist_ok=True)
with (runtime / f".ctl-{port}.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    proc, args = find_service(root, port=port)
    if proc and command == "start":
        sys.exit(f"端口 {port} 的项目服务已运行（PID {proc.name}）")
    if proc and command == "daemon":
        print(f"端口 {port} 的项目服务已运行（PID {proc.name}）")
        sys.exit(0)
    env = {}
    if proc and command == "restart":
        try:
            entries = os.fsdecode((proc / "environ").read_bytes()).split("\0")
            env = dict(entry.split("=", 1) for entry in entries if "=" in entry)
        except FileNotFoundError:
            pass
        # Let the current app default replace the previous built-in limit.
        if env.get("OPENCV_IO_MAX_IMAGE_PIXELS") == "40000000":
            env.pop("OPENCV_IO_MAX_IMAGE_PIXELS")
    if command in ("start", "daemon", "restart"):
        env.update(os.environ)
        host = env["HOST"]
        interpreter = sys.executable if not args or os.getenv("PYTHON") else args[0]
        if command != "restart" or not proc:
            manage_collector(root, interpreter, env, "start", allow_partial=True)
        else:
            legacy, _ = find_service(root, socket=worker_socket(data_directory(root, env)))
            if legacy:
                sys.exit("请在页面停采后执行 ./ctl.sh collector-stop 和 ./ctl.sh collector-start，再重启 Web")
    if proc:
        try:
            stop_service(proc)
        except RuntimeError as exc:
            sys.exit(str(exc))
    elif command == "stop":
        print(f"端口 {port} 的项目服务未运行")
    if command in ("daemon", "restart"):
        start_background(root, port, host, interpreter, env)
if command == "start":
    os.execvpe(interpreter, web_args(interpreter, host, port), env)
PY
    ;;
  *) echo "用法：$0 build-cpu | build-gpu | build-window | window [workbench|detection] | build（GPU 别名） | start | daemon | status | stop | restart | collector-start | collector-status [组号] | collector-stop [组号] | collector-restart [组号]" >&2; exit 1 ;;
esac
