"""One GPU, three model aliases, and optional bounded research services."""
import asyncio
import contextlib
import hmac
import json
import logging
import math
import os
import signal
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

import legal_research
import legal_motion
import official_legal

log = logging.getLogger("uvicorn.error")
PROFILES = {
    "deepseek": ("casperhansen/deepseek-r1-distill-qwen-32b-awq", "deepseek_r1"),
    "nemotron": ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4", "nemotron_v3"),
    "qwen": ("Qwen/Qwen3-32B-AWQ", "qwen3"),
}
DEFAULT = os.environ.get("MODEL_PROFILE", "deepseek")
if DEFAULT not in PROFILES:
    raise ValueError("MODEL_PROFILE must be one of: " + ", ".join(PROFILES))
ALIASES = [DEFAULT] + [alias for alias in PROFILES if alias != DEFAULT]
AGENT_ALIAS = "langgraph-evidence"
LEGAL_ALIAS = legal_research.ALIAS
MOTION_ALIAS = legal_motion.ALIAS
LEGAL_LOOKUP_LOCK = asyncio.Lock()
AGENT_UPSTREAM = "http://127.0.0.1:8002"
AGENT_HTTP_TIMEOUT = int(os.getenv("AGENT_WORKFLOW_TIMEOUT", "6600")) + 60
KEY = os.environ.get("OPENAI_API_KEY", "")
PORT = int(os.environ.get("VLLM_WORKER_PORT", "8001"))
UPSTREAM = f"http://127.0.0.1:{PORT}"
START_TIMEOUT = int(os.environ.get("ENGINE_START_TIMEOUT", "1800"))
REQUEST_TIMEOUT = int(os.environ.get("ENGINE_REQUEST_TIMEOUT", "1800"))
CONTEXT = int(os.environ.get("MODEL_CONTEXT", "32768"))
LOCK = asyncio.Lock()
STOP_TIMEOUT = max(10, int(os.getenv("ENGINE_STOP_TIMEOUT", "60")))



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
        "--no-enable-log-requests", "--disable-uvicorn-access-log",
        "--shutdown-timeout", "15",
        "--kv-cache-dtype", setting(alias, "KV_CACHE_DTYPE", "auto"),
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
        # Ask the server to shut down first so multiprocessing can release resources.
        # Escalate only for a lingering isolated group, and do not start another GPU worker
        # until the previous group is gone.
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.send_signal(signal.SIGTERM)
            try:
                await asyncio.wait_for(proc.wait(), timeout=STOP_TIMEOUT)
            except asyncio.TimeoutError:
                pass

        def group_exists():
            try:
                os.killpg(proc.pid, 0)
                return True
            except ProcessLookupError:
                return False

        if group_exists():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            for _ in range(50):
                if not group_exists():
                    break
                await asyncio.sleep(0.1)
        if group_exists():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
        await proc.wait()
        # Orphaned worker children can briefly remain as zombies until reaped by tini.
        for _ in range(50):
            if not group_exists():
                self.proc = None
                return
            await asyncio.sleep(0.1)
        raise RuntimeError("Previous vLLM process group did not exit; retry after shutdown")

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
                   if k not in {"OPENAI_API_KEY", "OPENAI_API_KEYS", "VLLM_API_KEY", "WEBUI_SECRET_KEY", "QDRANT_API_KEY", "POSTGRES_PASSWORD", "DATABASE_URL", "LANGGRAPH_CHECKPOINT_KEY", "COURTLISTENER_API_TOKEN"}}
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
    # LangGraph still uses only DeepSeek and Nemotron; Qwen context overrides
    # must not alter the advertised workflow context.
    length = (2048 if alias == LEGAL_ALIAS else
              min(int(setting(model, "MODEL_CONTEXT", str(CONTEXT)))
                  for model in ("deepseek", "nemotron")) if alias == AGENT_ALIAS
              else min(int(setting(model, "MODEL_CONTEXT", str(CONTEXT))) for model in PROFILES)
              if alias == MOTION_ALIAS else int(setting(alias, "MODEL_CONTEXT", str(CONTEXT))))
    return {"id": alias, "object": "model", "created": 0, "owned_by": "local",
            "root": alias, "max_model_len": length}


async def agent_available(*, motion=False):
    if os.getenv("ENABLE_LANGGRAPH", "true").lower() != "true" or os.getenv("APP_DB", "postgresql") != "postgresql":
        return False
    try:
        async with httpx.AsyncClient(timeout=1, trust_env=False) as client:
            response = await client.get(AGENT_UPSTREAM + "/health")
            return (response.is_success and response.json().get("workflow") == AGENT_ALIAS
                    and (not motion or response.json().get("legal_motion") is True))
    except (httpx.HTTPError, ValueError, AttributeError):
        return False


def motion_research_available(token):
    return (legal_motion.enabled() and os.getenv("ENABLE_LEGAL_RESEARCH", "false").lower() == "true"
            and bool(token or official_legal.enabled()))


async def motion_available():
    return bool(motion_research_available(legal_research.configured_token())
                and await agent_available(motion=True))


async def proxy_agent(data):
    # No GPU lock here: the graph calls this router with direct base aliases.
    # Holding LOCK across the workflow would deadlock its own inference calls.
    if data.get("model") == MOTION_ALIAS and not await motion_available():
        return error("Legal-motion research is disabled or unavailable.", 503)
    if not await agent_available():
        return error("LangGraph is not ready. Check container logs or select a base model.", 503)
    client = httpx.AsyncClient(timeout=httpx.Timeout(AGENT_HTTP_TIMEOUT, connect=10), trust_env=False)
    upstream = None
    streaming = False
    try:
        req = client.build_request("POST", AGENT_UPSTREAM + "/v1/chat/completions",
                                   json=data, headers={"Authorization": f"Bearer {KEY}"})
        upstream = await client.send(req, stream=True)
        content_type = upstream.headers.get("content-type", "application/json")
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        if upstream.headers.get("X-Agent-Run-ID"):
            headers["X-Agent-Run-ID"] = upstream.headers["X-Agent-Run-ID"]
        if upstream.is_success and "text/event-stream" in content_type:
            async def events():
                try:
                    async for chunk in upstream.aiter_bytes():
                        yield chunk
                finally:
                    await upstream.aclose()
                    await client.aclose()
            streaming = True
            return StreamingResponse(events(), status_code=upstream.status_code,
                                     media_type=content_type, headers=headers)
        return Response(await upstream.aread(), status_code=upstream.status_code,
                        media_type=content_type, headers=headers)
    except httpx.HTTPError:
        return error("LangGraph request failed. Check private container logs and retry.", 503)
    finally:
        if not streaming:
            if upstream is not None:
                await upstream.aclose()
            await client.aclose()


async def public_legal_lookup(data):
    """Serve discovery results directly, never start a worker or forward chat context."""
    if not legal_research.configured_token():
        return error("Public legal lookup is disabled or not configured.", 503)
    if LEGAL_LOOKUP_LOCK.locked():
        return error("Another public legal lookup is running; try again shortly.", 429)
    async with LEGAL_LOOKUP_LOCK:
        try:
            content = await asyncio.wait_for(legal_research.lookup_response(data), timeout=25)
        except legal_research.LookupError as exc:
            return error(str(exc), exc.status)
        except asyncio.TimeoutError:
            return error("Public legal lookup timed out; no authority was verified.", 504)
    identity = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()),
                "model": LEGAL_ALIAS}
    if data.get("stream") is True:
        async def events():
            for delta, finish in (({"role": "assistant"}, None),
                                  ({"content": content}, None), ({}, "stop")):
                chunk = dict(identity, object="chat.completion.chunk",
                             choices=[{"index": 0, "delta": delta, "finish_reason": finish}])
                yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    return JSONResponse(dict(identity, object="chat.completion",
                             choices=[{"index": 0, "message": {"role": "assistant", "content": content},
                                       "finish_reason": "stop"}]))


@app.post(legal_motion.GATEWAY)
async def legal_motion_gateway(request: Request):
    # This route is private, loopback-only and authenticated. The agent never
    # receives the provider token; the request contains only enumerated keys.
    if not authorized(request):
        return error("Unauthorized", 401)
    token = legal_research.configured_token()
    if not motion_research_available(token):
        return error("Legal-motion research is disabled or unavailable.", 503)
    try:
        if len(await request.body()) > 2048:
            raise ValueError
        plan = legal_motion.validate_plan(legal_motion.strict_json((await request.body()).decode("utf-8")))
    except (ValueError, UnicodeError, TypeError):
        return error("Invalid restricted legal research plan.", 400)
    if LEGAL_LOOKUP_LOCK.locked():
        return error("Another legal lookup is running; retry later.", 429)
    async with LEGAL_LOOKUP_LOCK:
        try:
            result = await asyncio.wait_for(legal_motion.research(plan, token), timeout=legal_motion.GATEWAY_TIMEOUT)
            return JSONResponse(result)
        except legal_research.LookupError as exc:
            return error(str(exc), exc.status)
        except asyncio.TimeoutError:
            return error("Legal research timed out; no authority was approved.", 504)
        except Exception:
            return error("Legal research failed; no authority was approved.", 502)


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
    aliases = ALIASES + ([AGENT_ALIAS] if await agent_available() else [])
    if legal_research.configured_token():
        aliases += [LEGAL_ALIAS]
    if await motion_available():
        aliases += [MOTION_ALIAS]
    return {"object": "list", "data": [model_card(alias) for alias in aliases]}


@app.get("/v1/models/{alias}")
async def model(alias: str, request: Request):
    if not authorized(request):
        return error("Unauthorized", 401)
    if (alias in PROFILES or (alias == AGENT_ALIAS and await agent_available())
            or (alias == LEGAL_ALIAS and legal_research.configured_token())
            or (alias == MOTION_ALIAS and await motion_available())):
        return model_card(alias)
    return error("Unknown model", 404)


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
    if alias == LEGAL_ALIAS:
        if request.url.path != "/v1/chat/completions":
            return error("Public legal lookup accepts chat completions only", 400)
        return await public_legal_lookup(data)
    if alias in (AGENT_ALIAS, MOTION_ALIAS):
        if request.url.path != "/v1/chat/completions":
            return error("LangGraph accepts chat completions only", 400)
        return await proxy_agent(data)
    if alias not in PROFILES:
        return error("Unknown model; select an available alias from the model list", 404)

    # The client can explicitly override sampling; otherwise use the experimental
    # low-temperature Nemotron baseline. Never silently rewrite a supplied value.
    default_temperature = setting(alias, "DEFAULT_TEMPERATURE", "0.2" if alias == "nemotron" else "")
    if data.get("temperature") is None and default_temperature:
        try:
            value = float(default_temperature)
            if not math.isfinite(value) or not 0 <= value <= 2:
                raise ValueError
        except ValueError:
            return error("Invalid configured sampling temperature", 500)
        data["temperature"] = value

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
