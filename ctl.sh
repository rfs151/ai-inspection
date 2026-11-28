#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python=python3
if [[ -x .venv/bin/python ]]; then
  python=.venv/bin/python
fi
python="${PYTHON:-$python}"

command="${1:-start}"
if [[ "$command" == start || "$command" == daemon || "$command" == restart ]]; then
  export HOST="${HOST:-0.0.0.0}"
  export INSPECTION_ENGINE="${INSPECTION_ENGINE:-$PWD/build/inspection_engine}"
  if [[ ! -x "$INSPECTION_ENGINE" ]]; then
    echo "检测引擎不存在或不可执行，请先运行 ./ctl.sh build：$INSPECTION_ENGINE" >&2
    exit 1
  fi
fi

case "$command" in
  build)
    options=(-DINSPECTION_WITH_OPENCV_CUDA=ON)
    if [[ -z "${CUDACXX:-}" && -x /usr/local/cuda/bin/nvcc ]]; then
      export CUDACXX=/usr/local/cuda/bin/nvcc
    fi
    opencv_config="${OpenCV_DIR:-}"
    if [[ -z "$opencv_config" && -f build/opencv-cuda-sdk/lib/cmake/opencv4/OpenCVConfig.cmake ]]; then
      opencv_config="$PWD/build/opencv-cuda-sdk/lib/cmake/opencv4"
    fi
    if [[ -n "$opencv_config" ]]; then
      options+=("-DOpenCV_DIR=$opencv_config")
    fi
    if [[ -n "${CMAKE_CUDA_ARCHITECTURES:-}" ]]; then
      options+=("-DCMAKE_CUDA_ARCHITECTURES=$CMAKE_CUDA_ARCHITECTURES")
    fi
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMVS_ROOT="${MVS_ROOT:-/opt/MVS}" "${options[@]}"
    cmake --build build --parallel
    ;;
  start)
    exec "$python" -m uvicorn api.app:app --host "$HOST" --port "${PORT:-8100}" --no-access-log --timeout-graceful-shutdown 8
    ;;
  daemon|status|stop|restart)
    exec "$python" - "$command" <<'PY'
import fcntl
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
import urllib.request


def option(args, name, default):
    for index, arg in enumerate(args):
        if arg == name and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return default


def find_service(root, port):
    services = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if not proc.name.isdecimal() or (proc / "cwd").readlink() != root:
                continue
            args = os.fsdecode((proc / "cmdline").read_bytes()).rstrip("\0").split("\0")
            if args[1:4] == ["-m", "uvicorn", "api.app:app"] and int(option(args, "--port", "8000")) == port:
                services.append((proc, args))
        except (OSError, ValueError):
            continue
    if len(services) > 1:
        sys.exit(f"端口 {port} 找到多个项目服务，请检查进程后再试")
    return services[0] if services else (None, [])


def stop_service(proc):
    try:
        fd = os.pidfd_open(int(proc.name))
    except ProcessLookupError:
        return
    try:
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        if not select.select([fd], [], [], 30)[0]:
            sys.exit("服务未在 30 秒内完成关闭，请查看服务日志")
    except ProcessLookupError:
        pass
    finally:
        os.close(fd)
    print(f"服务已停止（PID {proc.name}）")


def data_directory(root, env):
    return Path(env.get("INSPECTION_DATA") or root / "data").resolve()


def start_background(root, port, host, interpreter, env):
    data = data_directory(root, env)
    data.mkdir(parents=True, exist_ok=True)
    log = data / "uvicorn.log"
    with log.open("ab") as output:
        service = subprocess.Popen([interpreter, "-m", "uvicorn", "api.app:app", "--host", host, "--port", str(port),
                                    "--no-access-log", "--timeout-graceful-shutdown", "8"],
                                   cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)

    address = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    address = f"[{address}]" if ":" in address else address
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and service.poll() is None:
        try:
            with opener.open(f"http://{address}:{port}/api/health", timeout=0.5) as response:
                healthy = json.load(response).get("status") == "ok"
            if healthy and service.poll() is None:
                print(f"服务已启动（PID {service.pid}，{host}:{port}），日志：{log}")
                return
        except (OSError, ValueError):
            pass
        time.sleep(0.2)
    if service.poll() is None:
        service.terminate()
    sys.exit(f"服务未能启动，请查看日志：{log}")


root = Path.cwd()
command = sys.argv[1]
port_value = os.getenv("PORT") or "8100"
if not port_value.isdecimal() or not 1 <= int(port_value) <= 65535:
    sys.exit("PORT 必须是 1–65535")
port = int(port_value)
if command == "status":
    proc, args = find_service(root, port)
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
    proc, args = find_service(root, port)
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
    if proc:
        stop_service(proc)
    elif command == "stop":
        print(f"端口 {port} 的项目服务未运行")
    if command in ("daemon", "restart"):
        env.update(os.environ)
        host = env["HOST"]
        interpreter = sys.executable if not args or os.getenv("PYTHON") else args[0]
        start_background(root, port, host, interpreter, env)
PY
    ;;
  *) echo "用法：$0 build | start | daemon | status | stop | restart" >&2; exit 1 ;;
esac
