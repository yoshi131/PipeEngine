"""MUSE user content. Only inline image bytes cross the HTTP trust boundary."""

from contextlib import contextmanager
from types import SimpleNamespace
import base64
import hashlib
import io
import re
import time

import numpy as np

PROJECTOR_SHA256 = "8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107"
MAX_IMAGES = 4
URL = re.compile(r"data:image/(png|jpeg|webp|bmp);base64,([A-Za-z0-9+/]+={0,2})")
PATCH, START, END = 200092, 200080, 200081


def source(part):
    if part["type"] == "image":
        src = part.get("source")
        if not isinstance(src, dict):
            raise ValueError("Expected an inline image source")
        if src.get("type") == "base64" and isinstance(src.get("data"), str):
            return (
                "data:"
                + str(src.get("media_type", "image/png"))
                + ";base64,"
                + src["data"]
            )
        return src.get("url")
    value = part.get("image_url")
    return value.get("url") if isinstance(value, dict) else value


def normalize(turns, enabled):
    """Keep image order and remove the base64 data before rendering the template."""
    clean, urls = [], []
    for turn in turns:
        content = turn.get("content") if isinstance(turn, dict) else None
        if not isinstance(content, list):
            clean.append(turn)
            continue
        if turn.get("role") != "user" or not 1 <= len(content) <= 32:
            raise ValueError("Expected 1 to 32 user content parts")
        parts = []
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("Invalid content part")
            kind = part.get("type")
            if kind in ("text", "input_text"):
                text = part.get("text")
                if not isinstance(text, str) or "<|" in text:
                    raise ValueError("Invalid text part")
                parts.append(dict(type="text", text=text))
            elif kind in ("image_url", "input_image", "image"):
                if not enabled:
                    raise ValueError("Image input requires --mmproj")
                if len(urls) >= MAX_IMAGES:
                    raise ValueError("At most four images per request")
                url = source(part)
                if not isinstance(url, str) or not URL.fullmatch(url):
                    raise ValueError(
                        "Expected a PNG, JPEG, BMP or WebP base64 data URL"
                    )
                urls.append(url)
                parts.append(dict(type="image"))
            else:
                raise ValueError("Unsupported user content part")
        if all(p["type"] == "text" for p in parts):
            parts = "".join(p["text"] for p in parts)
            if not parts.strip() or "<|" in parts:
                raise ValueError("Invalid text content")
        clean.append(dict(turn, content=parts))
    return clean, urls


def decode(url):
    from PIL import Image, ImageOps

    try:
        fmt, data = URL.fullmatch(url).groups()
        raw = base64.b64decode(data, validate=True)
        with Image.open(io.BytesIO(raw), formats=[fmt.upper()]) as im:
            if (
                max(im.size) > 8192
                or im.width * im.height > 16_000_000
                or getattr(im, "is_animated", False)
            ):
                raise ValueError("Unsupported dimensions or animation")
            im.load()
            im = ImageOps.exif_transpose(im)
            if "A" in im.getbands() or "transparency" in im.info:
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", im.size, "white")
                bg.paste(rgba, mask=rgba.getchannel("A"))
                return bg
            return im.convert("RGB")
    except (
        OSError,
        ValueError,
        Image.DecompressionBombError,
        AttributeError,
        SyntaxError,
        OverflowError,
    ) as exc:
        raise ValueError("Invalid or oversized still image") from exc


class Projector:
    def __init__(self, path):
        self.path = path.resolve(strict=True)
        self.identity = self.signature()
        with self.path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != PROJECTOR_SHA256:
                raise ValueError("Expected MUSE-Glimmer 1.5 Q8_0 mmproj GGUF")
        import PIL.Image
        import muse_projector

        self.grid = muse_projector.grid
        self.project = muse_projector.project

    def signature(self):
        st = self.path.stat()
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns

    def rows(self, im, count):
        if self.identity != self.signature():
            raise ValueError("Projector file changed")
        rows = self.project(im, self.path)
        if rows.shape != (count, 6656) or rows.dtype != np.uint16:
            raise ValueError("Invalid projected rows")
        return rows


def encode(codec, turns, urls, settings, projector):
    text = codec.tpl.render(turns, reasoning_effort=settings.reasoning_effort)
    ids = codec.tok.encode(text, parse_special=True)
    if (
        not ids
        or ids[0] != 200000
        or ids.count(PATCH) != len(urls)
        or codec.tok.decode(ids) != text
    ):
        raise ValueError("Image placeholder mismatch")
    images = [decode(url) for url in urls]
    counts = [int(np.prod(projector.grid(*im.size))) for im in images]
    # Each placeholder becomes an opening marker, projected rows and a closing marker.
    settings.remaining(len(ids) + sum(counts) + len(counts))
    blocks = []
    tokens = []
    for token in ids:
        if token != PATCH:
            tokens.append(token)
            continue
        i = len(blocks)
        tokens.append(START)
        blocks.append((len(tokens), projector.rows(images[i], counts[i])))
        tokens.extend([PATCH] * counts[i])
        tokens.append(END)
    return tokens, blocks


@contextmanager
def isolated(make, features, native, codec):
    if features is None:
        yield make
        return
    indices, rows = features
    original = make.bundle
    tensor = original[4]
    table = np.memmap(
        original[0].data.filename,
        mode="c",
        dtype="<u2",
        offset=int(tensor.data_offset),
        shape=(202048, 6656),
    )
    variant = make.variant
    make.reset(variant)
    try:
        make.bundle = (*original[:4], SimpleNamespace(data=table), original[5])

        @contextmanager
        def scoped(config):
            with make(config) as (seed, advance, tail):

                def prefill(x):
                    old = table[indices].copy()
                    try:
                        table[indices] = rows
                        return seed(x)
                    finally:
                        table[indices] = old

                yield prefill, advance, tail

        yield scoped
    finally:
        # Release the image handle while its private mapping is still alive.
        try:
            make.reset(variant)
        finally:
            make.bundle = original
        try:
            tokens = codec.encode([{"role": "user", "content": "Hello"}])
            with make(native.wide_config()) as (seed, _, _):
                seed(np.asarray(tokens, dtype="<i4"))
        except BaseException:
            make.close()
            raise


def infer(native, make, codec, turns, urls, settings, projector, tick, progress):
    import muse_generation

    start = time.perf_counter()
    tokens, blocks = encode(codec, turns, urls, settings, projector)
    elapsed = (time.perf_counter() - start) * 1000
    cap = settings.remaining(len(tokens))
    if hasattr(type(make), "infer"):
        data = muse_generation.generate(
            native,
            make,
            codec,
            tokens,
            cap,
            tick,
            None,
            settings,
            progress,
            time.perf_counter_ns,
            image_rows=blocks,
        )
    else:
        # Older sessions accept token IDs only. Reserve ordinary IDs absent
        # from the prompt, and use a copy-on-write embedding mapping.
        if settings.reasoning_budget_tokens:
            raise ValueError("Image thinking budget requires the 5c164 backend")
        spare = iter(sorted(set(range(200000)) - set(tokens), reverse=True))
        indices = []
        for pos, rows in blocks:
            ids = [next(spare) for _ in rows]
            tokens[pos : pos + len(ids)] = ids
            indices.extend(ids)
        features = (indices, np.concatenate([rows for _, rows in blocks]))
        with isolated(make, features, native, codec) as session:
            data = native.generate(tokens, cap, session, tick, time.perf_counter_ns)
            data["request_cached"] = make.cached
    data.update(vision_tokens=sum(len(rows) for _, rows in blocks), vision_ms=elapsed)
    return tokens, data
