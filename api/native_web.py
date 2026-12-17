"""Run the C++ HTTP frontend with a private Uvicorn business API."""
import argparse
import asyncio
from contextlib import closing, suppress
import logging
import os
from pathlib import Path
import secrets
import socket
import sqlite3

import uvicorn


async def stop_frontend(process):
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.terminate()
    await process.wait()


class NativeWebServer(uvicorn.Server):
    def __init__(self, config, frontend, data, port):
        super().__init__(config)
        self.frontend = frontend
        self.data = data
        self.public_port = port

    def log_lifecycle(self, message, level="info"):
        try:
            with closing(sqlite3.connect(self.data / "operations.sqlite3", timeout=0.75)) as db, db:
                db.execute("""CREATE TABLE IF NOT EXISTS operation_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                    category TEXT NOT NULL, level TEXT NOT NULL, source TEXT NOT NULL, message TEXT NOT NULL
                )""")
                db.execute("INSERT INTO operation_logs(category,level,source,message) VALUES('system',?,'web',?)",
                           (level, f"Web 服务{message} · 端口 {self.public_port} · PID {os.getpid()}"))
        except sqlite3.Error:
            logging.getLogger(__name__).exception("Cannot record Web lifecycle")

    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.frontend.returncode is not None:
            self.log_lifecycle("启动失败，C++ 前端已退出", "error")
        elif self.started:
            self.log_lifecycle("启动")

    async def shutdown(self, sockets=None):
        try:
            await super().shutdown(sockets=sockets)
        finally:
            await stop_frontend(self.frontend)
            self.log_lifecycle("退出")


async def serve(host, port):
    root = Path(__file__).resolve().parents[1]
    frontend = root / "build/inspection_web"
    data = Path(os.environ.get("INSPECTION_DATA", root / "data")).resolve()
    (data / ".collector").mkdir(mode=0o700, parents=True, exist_ok=True)
    os.environ["INSPECTION_PUBLIC_PORT"] = str(port)
    os.environ["INSPECTION_NATIVE_TOKEN"] = secrets.token_hex(32)
    os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "67108864")
    with socket.socket() as backend:
        backend.bind(("127.0.0.1", 0))
        process = await asyncio.create_subprocess_exec(
            frontend, host, str(port), str(backend.getsockname()[1]), str(os.getpid()), data)
        server = NativeWebServer(uvicorn.Config(
            "api.app:app", access_log=False, timeout_graceful_shutdown=8), process, data, port)
        service = asyncio.create_task(server.serve(sockets=[backend]))
        frontend_exit = asyncio.create_task(process.wait())
        try:
            await asyncio.wait((service, frontend_exit), return_when=asyncio.FIRST_COMPLETED)
            if frontend_exit.done() and not server.should_exit:
                server.should_exit = True
                await service
                raise SystemExit("C++ Web 服务已退出")
            await service
            if not server.started:
                raise SystemExit(1)
        finally:
            await stop_frontend(process)
            await frontend_exit


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    args = parser.parse_args()
    asyncio.run(serve(args.host, args.port))
