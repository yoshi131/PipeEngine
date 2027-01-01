"""Single-device MUSE 5c46 backend. No device access at import time."""

from pathlib import Path
import csv, os, time, re, hashlib
import numpy as np

MODEL_FILE = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
GPU = os.environ.get("PIPE2_MUSE_GPU_UUID")
DLL_HASH = os.environ.get("PIPE2_MUSE_DLL_SHA256", "").lower()
MANIFEST_HASH = "1277d81340b350c04debb93be0d41a5a1b9b9715109ee9aa7ab45a154324c996"


def checked(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("MUSE asset mismatch")
    return path


from contextlib import contextmanager
from threading import Lock
import ctypes as c


def factory(lib, bundle, Decision):
    P, I = c.c_void_p, c.c_int

    def bind(name, ret, *args):
        f = getattr(lib, name)
        f.restype = ret
        f.argtypes = args
        return f

    enable = bind("enable21", I, P, I)
    enable22 = bind("enable22", I, P, I, P)
    counts21 = bind("counts21", I, P, P)
    create = bind("m5_create", P, P, P, P, I, I)
    free = bind("m5_free", None, P)
    seed = bind("m5_seed", I, P, P, I)
    step = bind("tree25_next", I, P, I, P, P, P)
    cached = bind("session_cached", I, P)
    select = bind("select14", I, P, I)
    routes = bind("route_counts18", I, P, P)
    report = bind("profile14", I, P, P)
    wide = bind("m5_wide", I, P, I)
    pre = bind("m5_prefill", I, P, I)
    config = bind("probe_config", I, P, I, I, P)

    class Session:
        def __init__(self):
            self.lock = Lock()
            self.closed = False
            self.handle = None
            self.bundle = bundle
            self.cached = 0
            self.turn = 0
            self.variant = 0

        def reset(self, v):
            with self.lock:
                self._release()
                self.closed = False
                self.turn = 0
                self.variant = v

        def close(self):
            with self.lock:
                self._release()

        def _release(self):
            self.closed = True
            if self.handle:
                free(self.handle)
                self.handle = None

        @contextmanager
        def __call__(self, s):
            if not self.lock.acquire(False):
                raise RuntimeError("session busy")
            try:
                if self.closed:
                    raise RuntimeError("session closed")
                if s != dict(
                    mode="W",
                    arm="W",
                    plain=0,
                    wide=1,
                    uniform=0,
                    prefill=1,
                    threshold=8,
                    last_only=False,
                    fused=False,
                    target=-1,
                    synthetic=False,
                    experiment=0,
                ):
                    raise ValueError("session requires W")
                if self.handle is None:
                    _, _, w, d, embed, mask = self.bundle
                    h = self.handle = create(w, d, embed.data.ctypes.data, mask, 0)
                    if (
                        not h
                        or select(h, 6)
                        or enable(h, 2)
                        or wide(h, 1)
                        or pre(h, 1)
                        or config(h, 0, -1, None)
                    ):
                        raise RuntimeError("MUSE initialization")
                    import time as clock22

                    info = (I * 4)()
                    start22 = clock22.perf_counter()
                    if enable22(h, self.variant - 6, info):
                        detail = bind("muse_error", c.c_char_p)() or b"unknown"
                        raise RuntimeError("plan22: " + detail.decode("utf8", "replace"))
                    self.plan = list(info)
                    self.cal_ms = (clock22.perf_counter() - start22) * 1000
                h = self.handle
                self.turn += 1
                turn = self.turn
                active = True
                seeded = False

                def start(x):
                    nonlocal seeded
                    if (
                        not active
                        or seeded
                        or self.turn != turn
                        or x.ndim != 1
                        or x.dtype.name != "int32"
                        or not x.flags.c_contiguous
                    ):
                        raise ValueError("invalid seed")
                    first = seed(h, x.ctypes.data, len(x))
                    self.cached = cached(h)
                    if first < 0 or not 0 <= self.cached <= len(x):
                        raise RuntimeError("seed")
                    seeded = True
                    return first

                def advance(room):
                    if not active or not seeded or self.turn != turn:
                        raise RuntimeError("invalid state")
                    z = Decision()
                    stats = (I * 10)()
                    tim = (c.c_double * 5)()
                    if step(
                        h, room, c.byref(z), stats, tim
                    ) or not 1 <= z.emitted <= min(room, 16):
                        raise RuntimeError("step")
                    return dict(
                        ids=z.ids[: z.emitted],
                        accepted=z.accepted,
                        depth=stats[0],
                        next_depth=stats[1],
                        cooldown=stats[2],
                        disabled=stats[3],
                        pos=stats[4],
                        forks=stats[5],
                        secondary=stats[6],
                        gain=stats[7],
                        wide25=stats[8],
                        accepted25=stats[9],
                        ms=tim[0],
                        ordinary_ms=tim[1],
                        draft_ms=tim[2],
                        verify_ms=tim[3],
                        update_ms=tim[4],
                    )

                yield start, advance, None
                out = (c.c_double * 16)()
                self.hits = report(h, out)
                self.profile = list(out)
                counts = (I * 4)()
                if routes(h, counts) != 6:
                    raise ValueError("mode mismatch")
                self.routes = list(counts)
                usage = (I * 3)()
                if counts21(h, usage) != 2:
                    raise ValueError("dispatch mismatch")
                self.counts = list(usage)
            except BaseException:
                self._release()
                raise
            finally:
                active = False
                self.lock.release()

    return Session()


H, F, A, K, V = 6656, 19968, 4096, 256, 202048
layout = [
    ("attn_norm", H, 0),
    ("attn_q", H, A),
    ("attn_k", H, K),
    ("attn_v", H, K),
    ("attn_q_norm", 128, 0),
    ("attn_k_norm", 128, 0),
    ("attn_gate", H, A),
    ("attn_output", A, H),
    ("post_attention_norm", H, 0),
    ("ffn_norm", H, 0),
    ("ffn_gate", H, F),
    ("ffn_up", H, F),
    ("ffn_down", F, H),
    ("post_ffw_norm", H, 0),
]


class Weight(c.Structure):
    _fields_ = [("data", c.c_void_p), ("bytes", c.c_size_t), ("type", c.c_int)]


def target_weights(gguf, root, manifest_file):
    reader = gguf.GGUFReader(str(root / MODEL_FILE), "r")
    ts = {t.name: t for t in reader.tensors}
    assert len(ts) == len(reader.tensors) == 731 and c.sizeof(Weight) == 24
    manifest = {
        r["name"]: r
        for r in csv.DictReader(manifest_file.read_text("utf-8-sig").splitlines())
        if r["group"] == "target"
    }
    assert manifest.keys() == ts.keys()
    order = [(f"blk.{i}.{name}", n, m) for i in range(52) for name, n, m in layout] + [
        ("output_norm", H, 0),
        ("output", H, V),
    ]
    desc = (Weight * 730)()
    for i, (key, n, m) in enumerate(order + [("token_embd", H, V)]):
        t = ts[key + ".weight"]
        r = manifest[t.name]
        qt = int(t.tensor_type)
        assert tuple(t.shape) == ((n, m) if m else (n,)) and t.data.flags.c_contiguous
        assert (int(r["offset"]), int(r["bytes"]), r["type"]) == (
            t.data_offset,
            t.data.nbytes,
            t.tensor_type.name,
        )
        assert qt in (
            [30]
            if i == 730
            else [8, 10, 11, 12, 16, 17, 18, 19, 21, 22, 23, 29, 42] if m else [0]
        )
        if i < 730:
            desc[i] = Weight(t.data.ctypes.data, t.data.nbytes, qt)
    return reader, desc, ts["token_embd.weight"]


class Decision(c.Structure):
    _fields_ = [("accepted", c.c_int), ("emitted", c.c_int), ("ids", c.c_int * 16)]


def prepare(gguf, root, manifest_file):
    target, w, embed = target_weights(gguf, root, manifest_file)
    (draft_path,) = root.glob("dflash*.gguf")
    draft = gguf.GGUFReader(str(draft_path), "r")
    ts = {t.name: t for t in draft.tensors}
    head = [
        "enc.output_norm.weight",
        "fc.weight",
        "output_norm.weight",
        "selector_hidden.weight",
        "selector_predecessor.weight",
        "selector_successor.weight",
    ]
    block = "attn_conv_base attn_conv_proj.weight attn_k.weight attn_k_norm.weight attn_norm.weight attn_output.weight attn_q.weight attn_q_norm.weight attn_v.weight ffn_conv_base ffn_conv_proj.weight ffn_down.weight ffn_gate.weight ffn_norm.weight ffn_up.weight".split()
    names = head + [f"blk.{i}.{k}" for i in range(5) for k in block]
    assert set(names) == set(ts) and len(names) == len(draft.tensors) == 81
    expected = [(H,), (5 * H, H), (H,), (H, 256), (256, V), (256, V)] + [
        (H, 2, 2),
        (H, 1664),
        (H, 1024),
        (128,),
        (H,),
        (4096, H),
        (H, 4096),
        (128,),
        (H, 1024),
        (H, 2, 2),
        (H, 1664),
        (F, H),
        (H, F),
        (H,),
        (H, F),
    ] * 5
    types = [0, 12, 0, 30, 30, 30] + [
        0,
        30,
        12,
        0,
        0,
        12,
        12,
        0,
        12,
        0,
        30,
        12,
        12,
        0,
        12,
    ] * 5
    d = (Weight * 81)()
    for i, name in enumerate(names):
        t = ts[name]
        dims = expected[i]
        assert (
            tuple(t.shape) == dims + (1,) * (4 - len(dims))
            and int(t.tensor_type) == types[i]
        )
        assert t.data.flags.c_contiguous
        n = int(np.prod(dims))
        assert t.data.nbytes == {0: n * 4, 30: n * 2, 12: n // 256 * 144}[types[i]]
        d[i] = Weight(t.data.ctypes.data, t.data.nbytes, types[i])

    def attr(key, default):
        f = draft.get_field(key)
        return f.parts[f.data[0]].item() if f else default

    assert (
        attr("dflash.block_size", None) == 16
        and attr("dflash.selector_rank", None) == 256
    )
    assert (
        attr("dflash.logit_scale", 1) == 1
        and attr("dflash.final_logit_softcapping", 0) == 0
    )
    assert c.sizeof(Decision) == 72
    return target, draft, w, d, embed, int(attr("tokenizer.ggml.mask_token_id", 201818))


def digest(ids):
    if not all(type(i) is int and 0 <= i < 202048 for i in ids):
        raise ValueError("invalid token")
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


EOS_IDS = {200001, 200008}


def generate(tokens, cap, make, tick, clock):
    """Generate greedily from a token sequence using the supervised MUSE bridge."""
    if type(cap) is not int or cap < 1 or not tokens or len(tokens) + cap > 65536:
        raise ValueError("invalid context")
    digest(tokens)
    x = np.asarray(tokens, dtype="<i4")
    tick()
    rounds = []
    with make(wide_config()) as (seed, step, _):
        tick()
        start = clock()
        ids = [seed(x)]
        end_seed = clock()
        digest(ids)
        tick()
        while len(ids) < cap and ids[-1] not in EOS_IDS:
            tick()
            room = cap - len(ids)
            q = step(room)
            tick()
            part = q["ids"]
            if not 1 <= len(part) <= min(16, room) or EOS_IDS.intersection(part[:-1]):
                raise ValueError("invalid generation boundary")
            digest(part)
            ids.extend(part)
            if q["pos"] != len(tokens) + len(ids) - 1:
                raise ValueError("wrong KV position")
            rounds.append(q)
        end = clock()
    tick()
    return dict(
        ids=ids,
        stop="eos" if ids[-1] in EOS_IDS else "cap",
        rounds=rounds,
        seed_ms=(end_seed - start) / 1e6,
        decode_ms=(end - end_seed) / 1e6,
    )


def wide_config():
    return dict(
        mode="W",
        arm="W",
        plain=0,
        wide=1,
        uniform=0,
        prefill=1,
        threshold=8,
        last_only=False,
        fused=False,
        target=-1,
        synthetic=False,
        experiment=0,
    )


class Codec:
    def __init__(self, p):
        from muse_codec import Pack
        self.tok = self.tpl = Pack(p / "tokenizer")

    def encode(self, messages, reasoning_effort="low"):
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("missing user")
        start = int(messages[0]["role"] == "system")
        for i, m in enumerate(messages[start:]):
            if (
                m["role"] != ("assistant" if i % 2 else "user")
                or not isinstance(m["content"], str)
                or not m["content"].strip()
            ):
                raise ValueError("invalid turn")
        text = self.tpl.render(messages, reasoning_effort=reasoning_effort)
        x = self.tok.encode(text, parse_special=True)
        if x[0] != 200000 or self.tok.decode(x) != text:
            raise ValueError("tokenization mismatch")
        return x

    def decode(self, ids):
        return answer(self.tok.decode(ids))


def answer(raw):
    # Return only a public recipient, never the scratch channel.
    out = []
    for chunk in raw.split("<|eom|>"):
        m = re.fullmatch(
            r"\s*(?:<\|start\|>assistant)?\s*to=(user|commentary)<\|message\|>(.*)",
            chunk,
            re.S,
        )
        if m:
            body = re.split(r"<\|(?:eot|end_of_text|start)\|>", m[2])[0]
            out.append(body)
    return "\n".join(out).strip()


def load(dll, manifest, models):
    if not __debug__:
        raise RuntimeError("Model shape checks require non-optimized Python")
    if not GPU or not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", GPU) or os.environ.get("CUDA_VISIBLE_DEVICES") != GPU:
        raise RuntimeError("Expected the dedicated 5060 Ti UUID")
    from muse_gguf import muse_reader

    codec = Codec(models)
    bundle = prepare(muse_reader(), models, checked(manifest, MANIFEST_HASH))
    with os.add_dll_directory(str(Path(os.environ["CUDA_PATH"]) / "bin" / "x64")):
        lib = c.CDLL(str(checked(dll.resolve(), DLL_HASH)))
    if dll.name.lower() == "pipe2_muse164.dll":
        from muse_fast import Resident
        make = Resident(lib, bundle)
        try:
            make.select(8)
            make.infer(codec.encode([{"role":"user","content":"Hello"}]),1,lambda:None,None)
        except BaseException:
            make.close()
            raise
        return make, codec
    make = factory(lib, bundle, Decision)
    initialize(make, codec)
    return make, codec


def initialize(make, codec):
    """Fail startup before reporting readiness if the native session cannot run."""
    make.reset(7)
    try:
        tokens = codec.encode([{"role": "user", "content": "Hello"}])
        generate(tokens, 1, make, lambda: None, time.perf_counter_ns)
    except BaseException:
        make.close()
        raise
