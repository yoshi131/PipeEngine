"""Authenticated single-session MUSE API for PipeEngine. Qwen entry point stays separate."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import hmac
import json
import os
from pathlib import Path
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn
import muse_native as native

MODEL = "muse-glimmer-1.5-pipe2"
LIMIT = 1024 * 1024


def validate(body):
    if not isinstance(body, dict) or set(body) - {
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "reasoning_effort",
        "chat_template_kwargs",
        "stream",
        "stream_options",
        "n",
        "top_p",
    }:
        raise ValueError("Unsupported chat request")
    if body.get("model") != MODEL:
        raise ValueError("Unknown model")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise ValueError("Conflicting limits")
    cap = body.get("max_tokens", body.get("max_completion_tokens", 1024))
    if type(cap) != int or not 1 <= cap < 65536:
        raise ValueError("Invalid token limit")
    stream = body.get("stream", False)
    options = body.get("stream_options", {})
    if (
        type(stream) != bool
        or not isinstance(options, dict)
        or set(options) - {"include_usage"}
        or type(options.get("include_usage", False)) != bool
    ):
        raise ValueError("Invalid stream options")
    for k, v in [("temperature", 0), ("n", 1), ("top_p", 1)]:
        if type(body.get(k, v)) not in (int, float) or body.get(k, v) != v:
            raise ValueError("Only greedy single completions are supported")
    # MUSE has no off mode. Its lowest native effort is low.
    opts = body.get("chat_template_kwargs", {})
    if not isinstance(opts, dict) or set(opts) - {"enable_thinking", "reasoning_effort"}:
        raise ValueError("Unsupported chat_template_kwargs")
    if "enable_thinking" in opts and opts["enable_thinking"] is not False:
        raise ValueError("Only enable_thinking=false is supported")
    for source in (body, opts):
        effort = source.get("reasoning_effort", "low")
        if effort is False:
            continue
        if not isinstance(effort, str) or effort.strip().lower() not in (
            "low", "none", "off", "minimal", "disabled", "false"
        ):
            raise ValueError("Only low or disabled reasoning_effort is supported")
    turns = body.get("messages")
    if not isinstance(turns, list) or not turns:
        raise ValueError("Missing messages")
    role = "user"
    for i, t in enumerate(turns):
        if (
            not isinstance(t, dict)
            or set(t) != {"role", "content"}
            or not isinstance(t["content"], str)
            or not t["content"].strip()
            or "<|" in t["content"]
        ):
            raise ValueError("Expected plain text messages without control tokens")
        if i == 0 and t["role"] == "system":
            continue
        if t["role"] != role:
            raise ValueError("Invalid turn order")
        role = "assistant" if role == "user" else "user"
    if role != "assistant":
        raise ValueError("Last turn must be user")
    return turns, cap, stream, options.get("include_usage", False)


def create_app(make, codec, key, *, tick=lambda: None, observe=None, peer=None):
    if (
        not key
        or not key.isascii()
        or len(key) < 24
        or not key.isprintable()
        or key.strip() != key
    ):
        raise ValueError("Set a strong PIPE2_MUSE_KEY")
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="muse")

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    # The executor can outlive a disconnected client. Keep its slot until
    # actual completion, including when the requesting ASGI task is cancelled.
    pending = None

    def completed(future):
        nonlocal pending
        if pending is future:
            pending = None
        if not future.cancelled():
            future.exception()  # retrieve errors even if the client already left

    def error(status, reason):
        return JSONResponse(
            {
                "error": {
                    "message": reason,
                    "type": "invalid_request_error" if status < 500 else "server_error",
                }
            },
            status_code=status,
        )

    @app.middleware("http")
    async def auth(request, call_next):
        if peer is not None:
            if not await asyncio.to_thread(peer, request.scope.get("client")):
                return error(403, "Portal connection required")
            return await call_next(request)
        if not hmac.compare_digest(
            request.headers.get("authorization", "").encode(),
            ("Bearer " + key).encode(),
        ):
            return error(401, "Unauthorized")
        return await call_next(request)

    @app.get("/health")
    async def health():
        if make.closed:
            return error(503, "MUSE session unavailable")
        return {
            "status": "ok",
            "model": MODEL,
            "busy": pending is not None,
        }

    @app.get("/v1/models")
    async def models():
        if make.closed:
            return error(503, "MUSE session unavailable")
        return {
            "object": "list",
            "data": [{"id": MODEL, "object": "model", "owned_by": "pipeengine"}],
        }

    def infer(turns, cap, scope):
        x = codec.encode(turns)
        if len(x) + cap > 65536:
            raise ValueError("context")
        if hasattr(type(make), "infer"):
            data = make.infer(x, cap, tick, scope)
        else:
            data = native.generate(x, cap, make, tick, time.perf_counter_ns)
        text = codec.decode(data["ids"])
        if observe:
            observe(x, data)
        n = len(data["ids"])
        return (
            text,
            ("stop" if data["stop"] == "eos" else "length"),
            dict(prompt_tokens=len(x), completion_tokens=n, total_tokens=len(x) + n),
            dict(
                prompt_ms=data["seed_ms"],
                predicted_ms=data["decode_ms"],
                predicted_n=n - 1,
                cache_n=make.cached,
            ),
        )

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        nonlocal pending
        raw = bytearray()
        async for chunk in req.stream():
            if len(raw) + len(chunk) > LIMIT:
                return error(413, "Request too large")
            raw.extend(chunk)
        try:
            body = json.loads(raw)
            if peer is not None and isinstance(body, dict):
                if body.get("model") in (None, "any", "auto", "muse-glimmer-1.5-strata"):
                    body["model"] = MODEL
            turns, cap, stream, include = validate(body)
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            return error(400, "Invalid JSON request")
        except ValueError as exc:
            return error(400, str(exc))
        if make.closed:
            return error(503, "MUSE session unavailable")
        if pending is not None:
            return error(429, "MUSE is busy")
        # Admission and submission have no intervening await on this event loop.
        try:
            pending = asyncio.get_running_loop().run_in_executor(pool, infer, turns, cap, req.headers.get("X-PipeEngine-Session") or None)
            pending.add_done_callback(completed)
            text, finish, usage, timings = await asyncio.shield(pending)
        except ValueError:
            return error(400, "Invalid prompt or context length")
        except Exception:
            return error(500, "MUSE inference failed")
        base = dict(
            id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=MODEL
        )
        if not stream:
            return dict(
                **base,
                object="chat.completion",
                choices=[
                    dict(
                        index=0,
                        message=dict(role="assistant", content=text),
                        finish_reason=finish,
                    )
                ],
                usage=usage,
                timings=timings
            )

        # Buffer through public-channel parsing before sending any model output.
        async def events():
            def frame(choices, **kwargs):
                return (
                    "data: "
                    + json.dumps(
                        dict(
                            **base,
                            object="chat.completion.chunk",
                            choices=choices,
                            **kwargs
                        ),
                        ensure_ascii=False,
                    )
                    + "\n\n"
                )

            for delta, why in [
                ({"role": "assistant"}, None),
                ({"content": text}, None),
                ({}, finish),
            ]:
                yield frame([dict(index=0, delta=delta, finish_reason=why)])
            if include:
                yield frame([], usage=usage)
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def main():
    p = argparse.ArgumentParser()
    for name in ("dll", "manifest", "models"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    args = p.parse_args()
    if not 1024 <= args.port <= 65535 or args.port in (1234, 1235, 8080):
        p.error("Use a dedicated loopback port")
    key = os.environ["PIPE2_MUSE_KEY"]
    make, codec = native.load(args.dll, args.manifest, args.models)
    try:
        uvicorn.run(
            create_app(make, codec, key),
            host="127.0.0.1",
            port=args.port,
            access_log=False,
            proxy_headers=False,
        )
    finally:
        make.close()


if __name__ == "__main__":
    main()
