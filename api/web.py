"""Public Web service. The collector owns all inspection state."""
from http.client import HTTPException as UpstreamProtocolError
import os
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from starlette.concurrency import run_in_threadpool

from .worker_socket import WorkerConnection, worker_socket


ROOT = Path(__file__).resolve().parents[1]
SOCKET = worker_socket(Path(os.getenv("INSPECTION_DATA") or ROOT / "data"))
MAX_BODY = 24 * 1024 * 1024
HOP_HEADERS = {
    b"connection", b"keep-alive", b"proxy-authenticate", b"proxy-authorization",
    b"te", b"trailer", b"transfer-encoding", b"upgrade",
}

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


def forwarded_headers(headers, exclude):
    blocked = HOP_HEADERS | exclude | {
        token.strip().lower()
        for name, value in headers if name.lower() == b"connection"
        for token in value.split(b",")
    }
    return [(name.lower(), value) for name, value in headers if name.lower() not in blocked]


def forward(method, target, headers, body):
    connection = WorkerConnection(SOCKET, timeout=120)
    try:
        connection.putrequest(method, target, skip_host=True, skip_accept_encoding=True)
        headers = forwarded_headers(headers, {b"content-length", b"expect"})
        if not any(name == b"host" for name, _ in headers):
            connection.putheader("Host", "localhost")
        for name, value in headers:
            connection.putheader(name, value)
        connection.putheader("Content-Length", str(len(body)))
        connection.endheaders(body)
        with connection.getresponse() as upstream:
            response = Response(upstream.read(), status_code=upstream.status)
            response.raw_headers = forwarded_headers(
                [(name.encode("latin-1"), value.encode("latin-1"))
                 for name, value in upstream.getheaders()], {b"date", b"server"}
            )
            return response
    finally:
        connection.close()


@app.get("/")
def index():
    return FileResponse(ROOT / "web/index.html")


@app.api_route("/{path:path}", methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def collector_api(request: Request, path: str):
    if not (path.startswith("api/") or path in {"docs", "docs/oauth2-redirect", "redoc", "openapi.json"}):
        raise HTTPException(404, "Not Found")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY:
            raise HTTPException(413, "请求大小上限为 24 MiB")
        body.extend(chunk)
    target = request.scope.get("raw_path") or quote(request.scope["path"]).encode("ascii")
    if query := request.scope["query_string"]:
        target += b"?" + query
    try:
        return await run_in_threadpool(
            forward, request.method, target.decode("ascii"), request.headers.raw, body
        )
    except TimeoutError as exc:
        raise HTTPException(504, "采集服务响应超时") from exc
    except (OSError, EOFError) as exc:
        raise HTTPException(503, "采集服务不可用") from exc
    except UpstreamProtocolError as exc:
        raise HTTPException(502, "采集服务返回无效响应") from exc
