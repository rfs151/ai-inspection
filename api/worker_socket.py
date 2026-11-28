"""Unix socket shared by the Web service and the collector launcher."""
from http.client import HTTPConnection
from pathlib import Path
import socket
import hashlib


def layout_namespace(layout: str) -> str:
    return hashlib.sha256(layout.encode()).hexdigest()[:16] if layout else ""


def worker_socket(data: Path, group: int | None = None, layout: str = "") -> Path:
    scope = layout_namespace(layout)
    prefix = f"{scope}-" if scope else ""
    return data.resolve() / ".collector" / (f"{prefix}group-{group}.sock" if group is not None else "native.sock")


class WorkerConnection(HTTPConnection):
    def __init__(self, path: Path, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self.path = str(path)

    def connect(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(self.timeout)
            sock.connect(self.path)
        except BaseException:
            sock.close()
            raise
        self.sock = sock
