"""Find project services by their exact local launch arguments."""
import os
from pathlib import Path


def option(args, name, default):
    for index, arg in enumerate(args):
        if arg == name and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return default


def find_service(root, *, port=None, socket=None):
    services = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if not proc.name.isdecimal() or (proc / "cwd").readlink() != root:
                continue
            args = os.fsdecode((proc / "cmdline").read_bytes()).rstrip("\0").split("\0")
            uvicorn = len(args) >= 4 and args[1:3] == ["-m", "uvicorn"]
            if socket is not None:
                legacy = socket.name == "native.sock" and uvicorn and args[3] == "api.app:app" and option(args, "--uds", None) == str(socket.with_name("api.sock"))
                matches = args[1:3] == ["collector", str(socket)] or legacy
            else:
                web = args[1:3] == ["-m", "api.native_web"] or (
                    uvicorn and args[3] in ("api.web:app", "api.app:app"))
                matches = (web
                           and not option(args, "--uds", None) and int(option(args, "--port", "8000")) == port)
            if matches:
                services.append((proc, args))
        except (OSError, ValueError):
            continue
    if len(services) > 1:
        raise RuntimeError(f"{socket or port} 找到多个项目服务，请检查进程后再试")
    return services[0] if services else (None, [])


def collector_artifacts(data):
    """Return collector socket identities, including supervised groups between restarts."""
    directory = data / ".collector"
    return sorted({path.with_suffix(".sock") for pattern in ("*group-*.sock", "*group-*.systemd")
                   for path in directory.glob(pattern)})
