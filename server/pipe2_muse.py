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
import muse_generation
import muse_images

from muse_settings import MODEL, Settings, API_NAMES, add_arguments, startup
LIMIT = 1024 * 1024


def validate(body, defaults=Settings(), *, multipart=False):
    if not isinstance(body, dict) or set(body) - API_NAMES - {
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
    settings = defaults.request(body)
    stream = body.get("stream", False)
    options = body.get("stream_options", {})
    if (
        type(stream) != bool
        or not isinstance(options, dict)
        or set(options) - {"include_usage"}
        or type(options.get("include_usage", False)) != bool
    ):
        raise ValueError("Invalid stream options")
    if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
        raise ValueError("Only n=1 is supported")
    turns = body.get("messages")
    if not isinstance(turns, list) or not turns:
        raise ValueError("Missing messages")
    role = "user"
    for i, t in enumerate(turns):
        if (
            not isinstance(t, dict)
            or set(t) != {"role", "content"}
            or not (
                (multipart and isinstance(t["content"], list) and t["role"] == "user")
                or (isinstance(t["content"], str) and t["content"].strip() and "<|" not in t["content"])
            )
        ):
            raise ValueError("Expected plain text messages without control tokens")
        if i == 0 and t["role"] == "system":
            continue
        if t["role"] != role:
            raise ValueError("Invalid turn order")
        role = "assistant" if role == "user" else "user"
    if role != "assistant":
        raise ValueError("Last turn must be user")
    return turns, settings, stream, options.get("include_usage", False)


def create_app(make, codec, key, *, defaults=Settings(), projector=None, tick=lambda: None, observe=None, peer=None):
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
            "images": projector is not None,
        }

    @app.get("/v1/models")
    async def models():
        if make.closed:
            return error(503, "MUSE session unavailable")
        return {
            "object": "list",
            "data": [{"id": MODEL, "object": "model", "owned_by": "pipeengine"}],
        }

    def infer(turns, settings, scope=None, progress=None, urls=()):
        if urls:
            x, data = muse_images.infer(native, make, codec, turns, urls, settings, projector, tick, progress)
        else:
            level = settings.reasoning_effort
            x = codec.encode(turns) if level == "low" else codec.encode(turns, reasoning_effort=level)
            cap = settings.remaining(len(x))
            data = muse_generation.generate(
                native, make, codec, x, cap, tick, scope, settings, progress, time.perf_counter_ns
            )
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
                **{k: data[k] for k in ("vision_tokens", "vision_ms") if k in data},
            ),
        )

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        nonlocal pending
        raw = bytearray()
        async for chunk in req.stream():
            if len(raw) + len(chunk) > LIMIT * (16 if projector is not None else 1):
                return error(413, "Request too large")
            raw.extend(chunk)
        try:
            body = json.loads(raw)
            if peer is not None and isinstance(body, dict):
                if body.get("model") in (None, "any", "auto", "muse-glimmer-1.5-strata"):
                    body["model"] = MODEL
            turns, settings, stream, include = validate(body, defaults, multipart=True)
            turns, urls = muse_images.normalize(turns, projector is not None)
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            return error(400, "Invalid JSON request")
        except ValueError as exc:
            return error(400, str(exc))
        if make.closed:
            return error(503, "MUSE session unavailable")
        if settings.sampling and not hasattr(type(make), "sample"):
            return error(400, "Sampling requires the MUSE 5c164 target backend")
        if pending is not None:
            return error(429, "MUSE is busy")
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        sent = ""
        checked = 0

        def progress(ids):
            # Decode only the same public channels as a completed response.
            # Hold partial UTF-8 and possible control markers until stable.
            nonlocal sent, checked
            if len(ids) - checked < max(8, len(ids) // 256):
                return
            checked = len(ids)
            public = codec.decode(ids).rstrip("\ufffd")
            cut = public.rfind("<")
            if cut >= 0 and ">" not in public[cut:]:
                public = public[:cut].rstrip()
            if public.startswith(sent) and len(public) > len(sent):
                loop.call_soon_threadsafe(queue.put_nowait, public[len(sent):])
                sent = public

        # No await between checking the slot and publishing the future.
        live = stream and hasattr(type(make), "stream_infer")
        scope = req.headers.get("X-PipeEngine-Session") or None
        job = pending = loop.run_in_executor(pool, infer, turns, settings, scope,
                                             progress if live else None, urls)
        job.add_done_callback(completed)
        job.add_done_callback(lambda _: queue.put_nowait(None))
        first = await queue.get()
        if first is None:
            try:
                text, finish, usage, timings = job.result()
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

            def delta(content, why=None):
                return frame([dict(index=0, delta=content, finish_reason=why)])

            yield delta({"role": "assistant"})
            part = first
            while part is not None:
                yield delta({"content": part})
                part = await queue.get()
            try:
                final, reason, counts, _ = job.result()
                if not final.startswith(sent):
                    raise ValueError("inconsistent response prefix")
            except Exception:
                yield 'data: {"error":{"message":"MUSE inference failed"}}\n\n'
                return
            if len(final) > len(sent) or not sent:
                yield delta({"content": final[len(sent):]})
            yield delta({}, reason)
            if include:
                yield frame([], usage=counts)
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def main():
    p = argparse.ArgumentParser()
    for name in ("dll", "manifest", "models"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    add_arguments(p)
    args = p.parse_args()
    try:
        defaults = startup(args)
        projector = muse_images.Projector(args.mmproj) if args.mmproj else None
    except (OSError, ValueError, ImportError, RecursionError) as exc:
        p.error(str(exc))
    if not 1024 <= args.port <= 65535 or args.port in (1234, 1235, 8080):
        p.error("Use a dedicated loopback port")
    key = os.environ["PIPE2_MUSE_KEY"]
    make, codec = native.load(args.dll, args.manifest, args.models)
    try:
        uvicorn.run(
            create_app(make, codec, key, defaults=defaults, projector=projector),
            host="127.0.0.1",
            port=args.port,
            access_log=False,
            proxy_headers=False,
        )
    finally:
        make.close()


if __name__ == "__main__":
    main()
