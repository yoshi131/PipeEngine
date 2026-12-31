"""Extract the standard Qwen4 vocabulary without importing torch."""
import argparse
import os
from pathlib import Path


def _gpt2_unicode_to_bytes():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def export_tokenizer_from_gguf(reader, out_dir: str):
    """GGUF メタデータ (tokenizer.ggml.tokens / token_type) から tiktoken.model と tokenizer_config.json を自動生成"""
    import base64, json
    tok_field = reader.fields.get("tokenizer.ggml.tokens")
    if tok_field is None:
        raise ValueError("Missing GGUF tokens")
    tokens = tok_field.contents()
    ttype_field = reader.fields.get("tokenizer.ggml.token_type")
    ttypes = ttype_field.contents() if ttype_field is not None else [1] * len(tokens)
    if (reader.fields["general.architecture"].contents() != "qwen4exp"
            or len(tokens) != 248320 or len(ttypes) != len(tokens)
            or any(int(t) != 1 for t in ttypes[:248044])
            or any(int(t) not in (3, 5) for t in ttypes[248044:])):
        raise ValueError("Unsupported Qwen4 vocabulary")
    os.makedirs(out_dir, exist_ok=True)
    u2b = _gpt2_unicode_to_bytes()

    vocab_path = os.path.join(out_dir, "tiktoken.model")
    added = {}
    n_base = 0
    with open(vocab_path, "w", encoding="utf-8", newline="\n") as f:
        for tid, (tok, tt) in enumerate(zip(tokens, ttypes)):
            s = tok.decode("utf-8", errors="replace") if isinstance(tok, (bytes, bytearray)) else str(tok)
            if int(tt) in (3, 5):  # CONTROL and UNUSED occupy the reserved range
                added[str(tid)] = {"content": s, "special": True}
            else:
                raw = bytes(u2b[ch] for ch in s) if all(ch in u2b for ch in s) else s.encode("utf-8")
                f.write(f"{base64.b64encode(raw).decode('ascii')} {tid}\n")
                n_base += 1
    cfg_path = os.path.join(out_dir, "tokenizer_config.json")
    with open(cfg_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"added_tokens_decoder": added}, f, ensure_ascii=False, indent=2)
    print(f"[TOK] exported {n_base:,} base tokens + {len(added)} special tokens -> {out_dir}", flush=True)

if __name__ == "__main__":
    from gguf import GGUFReader
    parser = argparse.ArgumentParser()
    parser.add_argument("gguf", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output directory")
    export_tokenizer_from_gguf(GGUFReader(str(args.gguf), "r"), args.out)
