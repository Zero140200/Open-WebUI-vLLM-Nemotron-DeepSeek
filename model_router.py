"""One GPU, two OpenAI-compatible model aliases, one active vLLM worker."""
import asyncio
import contextlib
import hmac
import logging
import os
import signal
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

log = logging.getLogger("uvicorn.error")
PROFILES = {
    "deepseek": ("casperhansen/deepseek-r1-distill-qwen-32b-awq", "deepseek_r1"),
    "nemotron": ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4", "nemotron_v3"),
}
DEFAULT = os.environ.get("MODEL_PROFILE", "deepseek")
if DEFAULT not in PROFILES:
    raise ValueError("MODEL_PROFILE must be deepseek or nemotron")
ALIASES = [DEFAULT] + [alias for alias in PROFILES if alias != DEFAULT]
KEY = os.environ.get("OPENAI_API_KEY", "")
PORT = int(os.environ.get("VLLM_WORKER_PORT", "8001"))
UPSTREAM = f"http://127.0.0.1:{PORT}"
START_TIMEOUT = int(os.environ.get("ENGINE_START_TIMEOUT", "1800"))
REQUEST_TIMEOUT = int(os.environ.get("ENGINE_REQUEST_TIMEOUT", "1800"))
CONTEXT = int(os.environ.get("MODEL_CONTEXT", "8192"))
LOCK = asyncio.Lock()


def setting(alias, name, fallback):
    """A per-model setting wins; retain old MODEL_ID/REVISION for the default only."""
    return os.environ.get(f"{alias.upper()}_{name}") or (
        os.environ.get(name) if alias == DEFAULT else None
    ) or fallback


def worker_command(alias):
    model, parser = PROFILES[alias]
    args = [
        "vllm", "serve", setting(alias, "MODEL_ID", model),
        "--host", "127.0.0.1", "--port", str(PORT),
        "--served-model-name", alias,
        "--max-model-len", setting(alias, "MODEL_CONTEXT", str(CONTEXT)),
        "--gpu-memory-utilization", os.environ.get("GPU_MEMORY_UTILIZATION", "0.85"),
        "--reasoning-parser", parser,
    ]
    if alias == "nemotron":
        args += ["--moe-backend", "marlin"]
    revision = setting(alias, "MODEL_REVISION", "")
    if revision:
        args += ["--revision", revision]
    return args


class Worker:
    def __init__(self):
        self.proc = None
        self.active = None
        self.loading = None
        self.error = None

    async def stop(self):
        proc = self.proc
        self.active = None
        self.loading = None
        if proc is None:
            return
        # vLLM starts GPU worker children; kill the whole isolated process group.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(proc.wait(), timeout=30)
        except asyncio.TimeoutError:
            pass
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        await proc.wait()
        self.proc = None

    async def ready(self, alias):
        if self.proc is None or self.proc.returncode is not None:
            return False
        try:
            async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
                res = await client.get(f"{UPSTREAM}/v1/models")
                return res.status_code == 200 and any(
                    item.get("id") == alias for item in res.json().get("data", [])
                )
        except (httpx.HTTPError, ValueError, TypeError):
            return False

    async def ensure(self, alias):
        if self.active == alias and await self.ready(alias):
            return
        await self.stop()
        self.loading = alias
        self.error = None
        log.info("Loading vLLM model %s", alias)
        try:
            # The router authenticates; worker is private loopback only. Never put secrets in argv.
            env = {k: v for k, v in os.environ.items()
                   if k not in {"OPENAI_API_KEY", "OPENAI_API_KEYS", "VLLM_API_KEY", "WEBUI_SECRET_KEY", "QDRANT_API_KEY", "POSTGRES_PASSWORD", "DATABASE_URL"}}
            self.proc = await asyncio.create_subprocess_exec(
                *worker_command(alias), env=env, start_new_session=True
            )
            deadline = time.monotonic() + START_TIMEOUT
            while time.monotonic() < deadline:
                if self.proc.returncode is not None:
                    raise RuntimeError(f"vLLM exited with code {self.proc.returncode}; inspect container logs")
                if await self.ready(alias):
                    self.active = alias
                    self.loading = None
                    log.info("Model %s ready", alias)
                    return
                await asyncio.sleep(1)
            raise RuntimeError(f"Model {alias} did not become ready within {START_TIMEOUT}s")
        except BaseException as exc:
            self.error = str(exc) if isinstance(exc, RuntimeError) else "Worker startup interrupted or failed"
            await self.stop()
            if isinstance(exc, asyncio.CancelledError):
                raise
            log.error("Model %s failed: %s", alias, self.error)
            raise RuntimeError(self.error) from exc


worker = Worker()


async def preload():
    async with LOCK:
        try:
            await worker.ensure(DEFAULT)
        except RuntimeError:
            # Leave the router and UI accessible, including the alternate model.
            pass


@asynccontextmanager
async def lifespan(app):
    task = None
    if os.environ.get("PRELOAD_MODEL", "false").lower() == "true":
        task = asyncio.create_task(preload())
    try:
        yield
    finally:
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await worker.stop()


app = FastAPI(lifespan=lifespan)


def error(message, status=503):
    return JSONResponse({"error": {"message": message, "type": "model_router_error",
                                   "code": str(status)}}, status_code=status)


def authorized(request):
    return bool(KEY) and hmac.compare_digest(
        request.headers.get("authorization", "").encode(), f"Bearer {KEY}".encode()
    )


def model_card(alias):
    return {"id": alias, "object": "model", "created": 0, "owned_by": "local",
            "root": alias, "max_model_len": int(setting(alias, "MODEL_CONTEXT", str(CONTEXT)))}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/status")
async def status(request: Request):
    if not authorized(request):
        return error("Unauthorized", 401)
    return {"active": worker.active, "loading": worker.loading, "error": worker.error}


@app.get("/v1/models")
async def models(request: Request):
    if not authorized(request):
        return error("Unauthorized", 401)
    return {"object": "list", "data": [model_card(alias) for alias in ALIASES]}


@app.get("/v1/models/{alias}")
async def model(alias: str, request: Request):
    if not authorized(request):
        return error("Unauthorized", 401)
    return model_card(alias) if alias in PROFILES else error("Unknown model", 404)


@app.post("/v1/chat/completions")
@app.post("/v1/completions")
async def completion(request: Request):
    if not authorized(request):
        return error("Unauthorized", 401)
    try:
        data = await request.json()
    except ValueError:
        return error("Invalid JSON", 400)
    if not isinstance(data, dict) or not isinstance(data.get("model"), str):
        return error("A model alias is required", 400)
    alias = data["model"]
    if alias not in PROFILES:
        return error("Unknown model; select nemotron or deepseek", 404)

    # Serialize requests, including the entire streaming lifetime. This prevents
    # switching away from a live generation and avoids two GPU workers at once.
    await LOCK.acquire()
    client = None
    upstream = None
    streaming = False
    try:
        await worker.ensure(alias)
        if await request.is_disconnected():
            return error("Client disconnected", 499)
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(REQUEST_TIMEOUT, connect=10), trust_env=False
        )
        outbound = client.build_request("POST", f"{UPSTREAM}{request.url.path}", json=data)
        upstream = await client.send(outbound, stream=True)
        content_type = upstream.headers.get("content-type", "application/json")

        if upstream.is_success and "text/event-stream" in content_type:
            async def events():
                try:
                    async for chunk in upstream.aiter_bytes():
                        yield chunk
                finally:
                    try:
                        await upstream.aclose()
                        await client.aclose()
                    finally:
                        LOCK.release()
            streaming = True
            return StreamingResponse(events(), status_code=upstream.status_code,
                                     media_type=content_type,
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        return Response(await upstream.aread(), status_code=upstream.status_code,
                        media_type=content_type)
    except (RuntimeError, httpx.HTTPError) as exc:
        log.warning("Inference unavailable for %s: %s", alias, type(exc).__name__)
        return error(f"Model {alias} unavailable; inspect container logs and retry.")
    finally:
        if not streaming:
            try:
                if upstream is not None:
                    await upstream.aclose()
                if client is not None:
                    await client.aclose()
            finally:
                LOCK.release()
