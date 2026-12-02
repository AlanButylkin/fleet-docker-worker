"""Unified Fleet Worker Protocol v1 — Container/VM HTTP & Playwright Worker."""

from __future__ import annotations

import base64
import hmac
import json
import os
import socket
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Literal, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

SupportedMethod = Literal["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"]
SUPPORTED_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"}

WORKER_ID = os.getenv("WORKER_ID") or os.getenv("HOSTNAME") or socket.gethostname() or "docker-worker"
PROVIDER_NAME = os.getenv("PROVIDER_NAME", "docker")
ENABLE_PLAYWRIGHT = os.getenv("ENABLE_PLAYWRIGHT", "0").strip().lower() in {"1", "true", "yes"}
DEFAULT_TIMEOUT_SEC = float(os.getenv("DEFAULT_TIMEOUT_SEC", "20"))
MAX_TIMEOUT_SEC = float(os.getenv("MAX_TIMEOUT_SEC", "120"))


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _get_auth_token() -> str:
    return os.getenv("FLEET_AUTH_TOKEN", "").strip()


def _is_authorized(request: Request) -> bool:
    expected = _get_auth_token()
    if not expected:
        return True

    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if hmac.compare_digest(token, expected):
            return True

    fleet_header = request.headers.get("x-fleet-token", "").strip()
    if fleet_header and hmac.compare_digest(fleet_header, expected):
        return True

    return False


def _merge_url_params(url: str, params: dict[str, Any]) -> str:
    if not params:
        return url
    parts = urlsplit(url)
    existing = parse_qsl(parts.query, keep_blank_values=True)
    for key, val in params.items():
        if val is None:
            continue
        if isinstance(val, (list, tuple)):
            for item in val:
                existing.append((str(key), str(item)))
        else:
            existing.append((str(key), str(val)))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(existing), parts.fragment))


def _prepare_headers_and_body(
    headers: dict[str, str],
    body: Optional[str],
    json_body: Any,
) -> tuple[dict[str, str], Optional[bytes], Any]:
    clean_headers = {str(k): str(v) for k, v in (headers or {}).items()}
    if json_body is not None:
        if not any(k.lower() == "content-type" for k in clean_headers):
            clean_headers["Content-Type"] = "application/json"
        return clean_headers, None, json_body
    if body is not None:
        return clean_headers, body.encode("utf-8"), None
    return clean_headers, None, None


def _encode_body(raw_bytes: bytes, content_type: str, return_body: bool) -> tuple[Optional[str], Optional[str]]:
    if not return_body or not raw_bytes:
        return ("" if return_body else None), None

    ctype = (content_type or "").lower()
    likely_binary = any(
        prefix in ctype
        for prefix in ("image/", "audio/", "video/", "application/octet-stream", "application/pdf", "application/zip")
    )
    if not likely_binary:
        try:
            return raw_bytes.decode("utf-8"), None
        except UnicodeDecodeError:
            pass
    return None, base64.b64encode(raw_bytes).decode("ascii")


class ExecuteRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    url: str
    method: str = "GET"
    headers: dict[str, str] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    body: Optional[str] = None
    json_body: Any = None
    timeout_sec: float = DEFAULT_TIMEOUT_SEC
    follow_redirects: bool = True
    render_js: bool = False
    return_body: bool = True


class ExecuteResponse(BaseModel):
    request_id: str
    ok: bool
    worker_id: str
    provider: str
    upstream_status: Optional[int] = None
    final_url: Optional[str] = None
    headers: dict[str, str] = Field(default_factory=dict)
    body_text: Optional[str] = None
    body_base64: Optional[str] = None
    elapsed_ms: int
    error: Optional[str] = None


class _WorkerState:
    http_client: Optional[httpx.AsyncClient] = None
    playwright_cm: Any = None
    playwright: Any = None
    browser: Any = None


state = _WorkerState()


async def _get_browser() -> Any:
    if state.browser is not None:
        return state.browser
    from playwright.async_api import async_playwright

    state.playwright_cm = async_playwright()
    state.playwright = await state.playwright_cm.__aenter__()
    state.browser = await state.playwright.chromium.launch(
        headless=True,
        args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
    )
    return state.browser


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.http_client = httpx.AsyncClient(
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
    )
    try:
        yield
    finally:
        if state.http_client is not None:
            await state.http_client.aclose()
        if state.browser is not None:
            await state.browser.close()
        if state.playwright_cm is not None:
            await state.playwright_cm.__aexit__(None, None, None)


app = FastAPI(title="Fleet Compute Worker", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    capabilities = ["http", "get", "post", "put", "patch", "delete", "head"]
    if ENABLE_PLAYWRIGHT:
        capabilities.append("playwright")
    capabilities.append("run_code")
    return {
        "ok": True,
        "worker_id": WORKER_ID,
        "provider": PROVIDER_NAME,
        "capabilities": capabilities,
        "timestamp": _utc_iso(),
    }


@app.post("/run-code")
async def run_code(request: Request) -> JSONResponse:
    if not _is_authorized(request):
        return JSONResponse(status_code=401, content={"ok": False, "error": "unauthorized"})
    import asyncio
    import sys
    import tempfile

    start = time.perf_counter()
    try:
        body = await request.json()
        if not isinstance(body, dict) or not isinstance(body.get("code"), str) or not body["code"].strip():
            raise ValueError("JSON body must contain non-empty string 'code'")
    except Exception as exc:
        return JSONResponse(status_code=400, content={"ok": False, "error": f"invalid payload: {exc}"})

    request_id = str(body.get("request_id") or uuid.uuid4())
    code_src = body["code"]
    input_obj = body.get("input")
    timeout_sec = max(1.0, min(float(body.get("timeout_sec") or 60.0), 120.0))

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code_src)
            tmp_path = tf.name
        sub_env = os.environ.copy()
        sub_env["FLEET_INPUT_JSON"] = json.dumps(input_obj if input_obj is not None else {})
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            tmp_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=sub_env,
        )
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            return JSONResponse(
                status_code=200,
                content={
                    "request_id": request_id,
                    "ok": False,
                    "worker_id": WORKER_ID,
                    "provider": PROVIDER_NAME,
                    "exit_code": -1,
                    "stdout": "",
                    "stderr": "",
                    "result": None,
                    "elapsed_ms": elapsed_ms,
                    "error": f"code execution timed out after {timeout_sec}s",
                },
            )
        stdout_str = out_b.decode("utf-8", errors="replace")
        stderr_str = err_b.decode("utf-8", errors="replace")
        parsed_result: Any = None
        try:
            parsed_result = json.loads(stdout_str.strip()) if stdout_str.strip() else None
        except Exception:
            parsed_result = None
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return JSONResponse(
            status_code=200,
            content={
                "request_id": request_id,
                "ok": proc.returncode == 0,
                "worker_id": WORKER_ID,
                "provider": PROVIDER_NAME,
                "exit_code": proc.returncode,
                "stdout": stdout_str,
                "stderr": stderr_str,
                "result": parsed_result,
                "elapsed_ms": elapsed_ms,
                "error": None if proc.returncode == 0 else (stderr_str.strip()[:400] or f"exit_code={proc.returncode}"),
            },
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


async def _run_httpx(
    req: ExecuteRequest,
    method: str,
    target_url: str,
    timeout_sec: float,
) -> ExecuteResponse:
    start = time.perf_counter()
    clean_headers, raw_content, json_payload = _prepare_headers_and_body(
        req.headers, req.body, req.json_body
    )
    assert state.http_client is not None
    resp = await state.http_client.request(
        method=method,
        url=target_url,
        headers=clean_headers,
        content=raw_content,
        json=json_payload,
        timeout=timeout_sec,
        follow_redirects=req.follow_redirects,
    )
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    resp_headers = {k: v for k, v in resp.headers.items()}
    body_text, body_base64 = _encode_body(
        resp.content, resp.headers.get("content-type", ""), req.return_body
    )
    return ExecuteResponse(
        request_id=req.request_id,
        ok=True,
        worker_id=WORKER_ID,
        provider=PROVIDER_NAME,
        upstream_status=resp.status_code,
        final_url=str(resp.url),
        headers=resp_headers,
        body_text=body_text,
        body_base64=body_base64,
        elapsed_ms=elapsed_ms,
        error=None,
    )


async def _run_playwright(
    req: ExecuteRequest,
    method: str,
    target_url: str,
    timeout_sec: float,
) -> ExecuteResponse:
    if method != "GET":
        raise ValueError("render_js=true only supports GET requests")

    start = time.perf_counter()
    browser = await _get_browser()
    context = await browser.new_context(
        extra_http_headers={str(k): str(v) for k, v in (req.headers or {}).items()}
    )
    try:
        page = await context.new_page()
        timeout_ms = int(timeout_sec * 1000)
        response = await page.goto(target_url, wait_until="networkidle", timeout=timeout_ms)
        status = response.status if response else None
        resp_headers = dict(response.headers) if response else {}
        body_text = await page.content() if req.return_body else None
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return ExecuteResponse(
            request_id=req.request_id,
            ok=True,
            worker_id=WORKER_ID,
            provider=PROVIDER_NAME,
            upstream_status=status,
            final_url=page.url,
            headers=resp_headers,
            body_text=body_text,
            body_base64=None,
            elapsed_ms=elapsed_ms,
            error=None,
        )
    finally:
        await context.close()


@app.post("/execute")
async def execute(request: Request) -> JSONResponse:
    if not _is_authorized(request):
        return JSONResponse(status_code=401, content={"ok": False, "error": "unauthorized"})

    try:
        raw_json = await request.json()
        payload = ExecuteRequest.model_validate(raw_json)
    except Exception as exc:
        return JSONResponse(
            status_code=400,
            content=ExecuteResponse(
                request_id=str(uuid.uuid4()),
                ok=False,
                worker_id=WORKER_ID,
                provider=PROVIDER_NAME,
                elapsed_ms=0,
                error=f"invalid request payload: {exc}",
            ).model_dump(),
        )

    start = time.perf_counter()
    method = (payload.method or "GET").strip().upper()
    if method not in SUPPORTED_METHODS:
        return JSONResponse(
            status_code=200,
            content=ExecuteResponse(
                request_id=payload.request_id,
                ok=False,
                worker_id=WORKER_ID,
                provider=PROVIDER_NAME,
                final_url=payload.url,
                elapsed_ms=0,
                error=f"unsupported method: {method}",
            ).model_dump(),
        )

    parsed = urlsplit(payload.url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return JSONResponse(
            status_code=200,
            content=ExecuteResponse(
                request_id=payload.request_id,
                ok=False,
                worker_id=WORKER_ID,
                provider=PROVIDER_NAME,
                final_url=payload.url,
                elapsed_ms=0,
                error="invalid url: must include http:// or https://",
            ).model_dump(),
        )

    target_url = _merge_url_params(payload.url, payload.params)
    timeout_sec = max(1.0, min(float(payload.timeout_sec or DEFAULT_TIMEOUT_SEC), MAX_TIMEOUT_SEC))

    try:
        if payload.render_js:
            if not ENABLE_PLAYWRIGHT:
                raise RuntimeError("render_js requested but ENABLE_PLAYWRIGHT is not enabled")
            result = await _run_playwright(payload, method, target_url, timeout_sec)
        else:
            result = await _run_httpx(payload, method, target_url, timeout_sec)
        return JSONResponse(status_code=200, content=result.model_dump())
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return JSONResponse(
            status_code=200,
            content=ExecuteResponse(
                request_id=payload.request_id,
                ok=False,
                worker_id=WORKER_ID,
                provider=PROVIDER_NAME,
                final_url=target_url,
                elapsed_ms=elapsed_ms,
                error=f"{type(exc).__name__}: {exc}",
            ).model_dump(),
        )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, log_level="info")
