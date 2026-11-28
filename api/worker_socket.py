"""Unix socket shared by the Web service and the collector launcher."""
from http.client import HTTPConnection
from pathlib import Path
import socket


def worker_socket(data: Path) -> Path:
    return data.resolve() / ".collector" / "api.sock"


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
