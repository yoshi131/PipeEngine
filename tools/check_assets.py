"""Read-only CPU preflight. Never load an engine DLL or start a listener."""
import argparse
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))


def check_muse(models):
    from muse_gguf import muse_reader
    import muse_native as native

    codec = native.Codec(models)
    codec.encode([{"role": "user", "content": "こんにちは"}])
    manifest = native.checked(ROOT / "src/muse/target.csv", native.MANIFEST_HASH)
    target, draft, *_ = native.prepare(muse_reader(), models, manifest)
    q2 = sum(int(t.tensor_type) == 42 for t in target.tensors)
    print(f"MUSE OK: target={len(target.tensors)}, Q2_0={q2}, draft={len(draft.tensors)}")


def check_qwen(model, tokenizer, template="legacy"):
    from pipe2_server import Qwen4Tokenizer

    entry = struct.Struct("<64sII4QQQII")
    with model.open("rb") as f:
        header = struct.unpack("<32I4Q32I", f.read(288))
        if header[:5] != (0x32504950, 1, 40, 2048, 248320):
            raise ValueError("Expected a full Qwen4-35B-A3B PIPE2 v1 file")
        count = header[28]
        if not 0 < count <= 10000:
            raise ValueError("Invalid tensor count")
        size = model.stat().st_size - ((288 + count * entry.size + 255) // 256 * 256)
        names = set()
        spans = []
        for _ in range(count):
            name, dtype, ndim, *tail = entry.unpack(f.read(entry.size))
            name = name.split(b"\0")[0]
            offset, length = tail[4:6]
            if (not name or name in names or dtype > 8 or not 1 <= ndim <= 4
                    or offset % 256 or not length or offset + length > size):
                raise ValueError(f"Invalid PIPE2 entry: {name!r}")
            names.add(name)
            spans.append((offset, offset + length))
        spans.sort()
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError("Overlapping PIPE2 entries")
        if not {b"token_embd.weight", b"output.weight"} <= names:
            raise ValueError("Missing embedding or output weights")

    tok = Qwen4Tokenizer(str(tokenizer), template=template)
    if not tok.enc or tok.enc.n_vocab != 248320 or len(tok._mergeable_ranks) != 248044:
        raise ValueError("Unexpected token count")
    for text, tid in (("<|endoftext|>", 248044), ("<|im_start|>", 248045), ("<|im_end|>", 248046)):
        if tok.tokenize_segment(text, allow_special=True) != [tid]:
            raise ValueError(f"Wrong control ID for {text}")
    text = "日本語 👩‍💻 123\nprint('ok')"
    if tok.decode(tok.tokenize_segment(text)) != text:
        raise ValueError("Qwen4 text round trip failed")
    print(f"Qwen4 OK: entries={count}, vocab={tok.enc.n_vocab} ({template})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="backend", required=True)
    s.add_parser("muse").add_argument("models", type=Path)
    q = s.add_parser("qwen4")
    q.add_argument("model", type=Path)
    q.add_argument("tokenizer", type=Path)
    q.add_argument("--chat-template", choices=("legacy", "official_text"), default="legacy")
    args = p.parse_args()
    if not __debug__:
        p.error("Do not use optimized Python")
    if args.backend == "muse":
        check_muse(args.models)
    else:
        check_qwen(args.model, args.tokenizer, args.chat_template)
