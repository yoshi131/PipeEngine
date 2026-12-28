"""
PipeEngine v2 パック変換器: GGUF -> .pipe2 (+ .ple4)
- MoE エキスパート: H256 Hadamard 回転 + Q3H_G128 (3.125 bpw, ビットプレーン分離)
- Dense / LM Head:  H256 Hadamard 回転 + Q4H_G64  (4.25 bpw)
- ゲート/Norm/Conv: BF16 / F32 完全保持
- token_embd:       BF16 (Host Pinned RAM)
- PLE テーブル:     別ファイル .ple4 (Q4_0, Host Pinned RAM, 9.84 GiB)
"""
import argparse
import math
import os
import struct
import sys
import time
import numpy as np
import torch

from gguf import GGUFReader, dequantize

PIPE2_MAGIC   = 0x32504950
PIPE2_VERSION = 1

DTYPE_F32       = 0
DTYPE_BF16      = 1
DTYPE_F16       = 2
DTYPE_Q4H_G64   = 3
DTYPE_Q3H_G128  = 4
DTYPE_Q4_0_PLE  = 5
DTYPE_Q2H_G128  = 6
DTYPE_Q3H_LM128 = 7
DTYPE_Q4H_LM64  = 8

LM8_CENTERS = torch.tensor(
    [-2.1519927, -1.3439093, -0.7560053, -0.2450942,
      0.2450942,  0.7560053,  1.3439093,  2.1519927],
    dtype=torch.float32,
)
LM8_MIDS = 0.5 * (LM8_CENTERS[:-1] + LM8_CENTERS[1:])

LM16_CENTERS = torch.tensor(
    [-2.732596, -2.069017, -1.618049, -1.256171,
     -0.942336, -0.656756, -0.388049, -0.128397,
      0.128397,  0.388049,  0.656756,  0.942336,
      1.256171,  1.618049,  2.069017,  2.732596],
    dtype=torch.float32,
)
LM16_MIDS = 0.5 * (LM16_CENTERS[:-1] + LM16_CENTERS[1:])

ALIGN = 256


def make_hadamard(n: int) -> torch.Tensor:
    """正規直交 Walsh-Hadamard 行列 H_n (n x n, H @ H.T = I)"""
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    h /= math.sqrt(n)
    return torch.from_numpy(h)


H128 = make_hadamard(128)


def fwht_last_dim_128(w: torch.Tensor) -> torch.Tensor:
    """最後の次元（128の倍数）を 128 ブロックごとに正規直交 Hadamard 回転 (WHT-128 ワープバタフライ対応)"""
    orig_shape = w.shape
    assert orig_shape[-1] % 128 == 0, f"last dim {orig_shape[-1]} not divisible by 128"
    x = w.reshape(-1, 128)
    y = torch.matmul(x, H128)
    return y.reshape(orig_shape)


def quantize_q4h_g64(w_np: np.ndarray) -> bytes:
    """H128 回転済み float32 配列 -> Q4H_G64 (64要素 = 2B fp16 scale + 32B nibbles = 34B, グループ別 MSE 最適スケール)"""
    w = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32))
    w = fwht_last_dim_128(w)
    g_all = w.reshape(-1, 64)
    n_grp = g_all.shape[0]
    out_chunks = []
    # ピーク RAM を抑えるため 524,288 グループ単位でチャンク処理
    chunk = 524288
    for s0 in range(0, n_grp, chunk):
        g = g_all[s0:s0 + chunk]
        amax = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        best_err = torch.full((g.shape[0],), float("inf"))
        best_s = (amax / 7.0).to(torch.float16)
        for alpha in (0.76, 0.82, 0.88, 0.94, 1.00):
            s = (amax * (alpha / 7.0)).to(torch.float16)
            sf = s.to(torch.float32).clamp(min=1e-8)
            q = torch.round(g / sf).clamp(-8, 7) * sf
            err = ((g - q) ** 2).sum(dim=1)
            mask = err < best_err
            best_err = torch.where(mask, err, best_err)
            best_s = torch.where(mask.unsqueeze(1), s, best_s)
        scale_f32 = best_s.to(torch.float32).clamp(min=1e-8)
        q = torch.round(g / scale_f32).clamp(-8, 7).to(torch.int32) + 8  # [0..15]
        q_u8 = q.to(torch.uint8).numpy()
        packed = (q_u8[:, 0::2] | (q_u8[:, 1::2] << 4))  # [N_grp, 32]
        d_u8 = best_s.numpy().view(np.uint8).reshape(-1, 2)  # [N_grp, 2]
        out_chunks.append(np.ascontiguousarray(np.concatenate([d_u8, packed], axis=1)))
    return b"".join(c.tobytes() for c in out_chunks)


def quantize_q3h_g128(w_np: np.ndarray) -> bytes:
    """H128 回転済み float32 配列 -> Q3H_G128 (128要素 = 2B fp16 scale + 32B lo2 + 16B hi1 = 50B, グループ別 MSE 最適スケール)"""
    w = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32))
    w = fwht_last_dim_128(w)
    g_all = w.reshape(-1, 128)
    n_grp = g_all.shape[0]
    out_chunks = []
    chunk = 262144
    for s0 in range(0, n_grp, chunk):
        g = g_all[s0:s0 + chunk]
        rms = (g ** 2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
        amax = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        best_err = torch.full((g.shape[0],), float("inf"))
        best_s = (rms * 0.74).to(torch.float16)
        cands = [rms * c for c in (0.55, 0.62, 0.68, 0.74, 0.80, 0.88, 0.96)] + [amax * (0.90 / 3.0)]
        for sc in cands:
            s = sc.to(torch.float16)
            sf = s.to(torch.float32).clamp(min=1e-8)
            q = torch.round(g / sf).clamp(-4, 3) * sf
            err = ((g - q) ** 2).sum(dim=1)
            mask = err < best_err
            best_err = torch.where(mask, err, best_err)
            best_s = torch.where(mask.unsqueeze(1), s, best_s)
        scale_f32 = best_s.to(torch.float32).clamp(min=1e-8)
        q = torch.round(g / scale_f32).clamp(-4, 3).to(torch.int32) + 4  # [0..7]
        q_u8 = q.to(torch.uint8).numpy()
        lo = q_u8 & 0x3
        lo2 = (lo[:, 0::4] | (lo[:, 1::4] << 2) | (lo[:, 2::4] << 4) | (lo[:, 3::4] << 6))
        hi = (q_u8 >> 2) & 0x1
        hi1 = (
            hi[:, 0::8]
            | (hi[:, 1::8] << 1)
            | (hi[:, 2::8] << 2)
            | (hi[:, 3::8] << 3)
            | (hi[:, 4::8] << 4)
            | (hi[:, 5::8] << 5)
            | (hi[:, 6::8] << 6)
            | (hi[:, 7::8] << 7)
        )
        d_u8 = best_s.numpy().view(np.uint8).reshape(-1, 2)  # [N_grp, 2]
        out_chunks.append(np.ascontiguousarray(np.concatenate([d_u8, lo2, hi1], axis=1)))
    return b"".join(c.tobytes() for c in out_chunks)


def quantize_q4h_lm64(w_np: np.ndarray) -> bytes:
    """H128 回転済み float32 配列 -> Q4H_LM64 (64要素 = 34B, Gaussian Lloyd-Max 16-level + LSQ 最適スケール)"""
    w = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32))
    w = fwht_last_dim_128(w)
    g_all = w.reshape(-1, 64)
    n_grp = g_all.shape[0]
    out_chunks = []
    chunk = 524288
    for s0 in range(0, n_grp, chunk):
        g = g_all[s0:s0 + chunk]
        rms = (g ** 2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
        best_err = torch.full((g.shape[0],), float("inf"))
        best_s = rms.to(torch.float16)
        for c in (0.94, 1.04):
            s = rms * c
            for _ in range(2):
                idx = torch.bucketize(g / s.clamp(min=1e-8), LM16_MIDS)
                cval = LM16_CENTERS[idx]
                s = ((g * cval).sum(dim=1, keepdim=True) / (cval * cval).sum(dim=1, keepdim=True).clamp(min=1e-8)).clamp(min=1e-8)
            sh = s.to(torch.float16)
            sf = sh.to(torch.float32).clamp(min=1e-8)
            idx = torch.bucketize(g / sf, LM16_MIDS)
            err = ((g - LM16_CENTERS[idx] * sf) ** 2).sum(dim=1)
            mask = err < best_err
            best_err = torch.where(mask, err, best_err)
            best_s = torch.where(mask.unsqueeze(1), sh, best_s)
        scale_f32 = best_s.to(torch.float32).clamp(min=1e-8)
        q_u8 = torch.bucketize(g / scale_f32, LM16_MIDS).to(torch.uint8).numpy()
        packed = (q_u8[:, 0::2] | (q_u8[:, 1::2] << 4))
        d_u8 = best_s.numpy().view(np.uint8).reshape(-1, 2)
        out_chunks.append(np.ascontiguousarray(np.concatenate([d_u8, packed], axis=1)))
    return b"".join(c.tobytes() for c in out_chunks)


def quantize_q3h_lm128(w_np: np.ndarray) -> bytes:
    """H128 回転済み float32 配列 -> Q3H_LM128 (128要素 = 50B, Gaussian Lloyd-Max 8-level + LSQ 最適スケール)"""
    w = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32))
    w = fwht_last_dim_128(w)
    g_all = w.reshape(-1, 128)
    n_grp = g_all.shape[0]
    out_chunks = []
    chunk = 262144
    for s0 in range(0, n_grp, chunk):
        g = g_all[s0:s0 + chunk]
        rms = (g ** 2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
        best_err = torch.full((g.shape[0],), float("inf"))
        best_s = rms.to(torch.float16)
        for c in (0.94, 1.04):
            s = rms * c
            for _ in range(2):
                idx = torch.bucketize(g / s.clamp(min=1e-8), LM8_MIDS)
                cval = LM8_CENTERS[idx]
                s = ((g * cval).sum(dim=1, keepdim=True) / (cval * cval).sum(dim=1, keepdim=True).clamp(min=1e-8)).clamp(min=1e-8)
            sh = s.to(torch.float16)
            sf = sh.to(torch.float32).clamp(min=1e-8)
            idx = torch.bucketize(g / sf, LM8_MIDS)
            err = ((g - LM8_CENTERS[idx] * sf) ** 2).sum(dim=1)
            mask = err < best_err
            best_err = torch.where(mask, err, best_err)
            best_s = torch.where(mask.unsqueeze(1), sh, best_s)
        scale_f32 = best_s.to(torch.float32).clamp(min=1e-8)
        q_u8 = torch.bucketize(g / scale_f32, LM8_MIDS).to(torch.uint8).numpy()
        lo = q_u8 & 0x3
        lo2 = (lo[:, 0::4] | (lo[:, 1::4] << 2) | (lo[:, 2::4] << 4) | (lo[:, 3::4] << 6))
        hi = (q_u8 >> 2) & 0x1
        hi1 = (
            hi[:, 0::8]
            | (hi[:, 1::8] << 1)
            | (hi[:, 2::8] << 2)
            | (hi[:, 3::8] << 3)
            | (hi[:, 4::8] << 4)
            | (hi[:, 5::8] << 5)
            | (hi[:, 6::8] << 6)
            | (hi[:, 7::8] << 7)
        )
        d_u8 = best_s.numpy().view(np.uint8).reshape(-1, 2)
        out_chunks.append(np.ascontiguousarray(np.concatenate([d_u8, lo2, hi1], axis=1)))
    return b"".join(c.tobytes() for c in out_chunks)


def to_bf16_bytes(w_np: np.ndarray) -> bytes:
    t = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32)).to(torch.bfloat16)
    return t.view(torch.uint16).numpy().tobytes()


def to_f32_bytes(w_np: np.ndarray) -> bytes:
    return np.ascontiguousarray(w_np, dtype=np.float32).tobytes()


def decide_dtype(name: str, shape: tuple, lloyd_max: bool = False, down_q4_layers: set | None = None) -> tuple[int, int]:
    """(dtype, is_host) を決定"""
    dt_q3 = DTYPE_Q3H_LM128 if lloyd_max else DTYPE_Q3H_G128
    dt_q4 = DTYPE_Q4H_LM64  if lloyd_max else DTYPE_Q4H_G64
    if name == "per_layer_token_embd.weight":
        return (DTYPE_Q4_0_PLE, 1)
    if name == "token_embd.weight":
        return (DTYPE_BF16, 1)
    if down_q4_layers and name.endswith(".ffn_down_exps.weight") and name.startswith("blk."):
        il = int(name.split(".")[1])
        if il in down_q4_layers:
            return (dt_q4, 0)
    if any(k in name for k in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")):
        return (dt_q3, 0)
    if any(k in name for k in ("ssm_beta_alpha", "indexer.q_proj", "indexer.k_proj", "ple_conv1d")):
        return (DTYPE_BF16, 0)
    if any(k in name for k in ("_norm", "ffn_gate_inp", "ssm_conv1d", "ssm_dt", "ssm_a")):
        return (DTYPE_F32, 0)
    # 256の倍数の入力軸を持つ 2D 行列は Q4H_G64 / Q4H_LM64
    if len(shape) >= 2 and (shape[0] % 256 == 0):
        return (dt_q4, 0)
    return (DTYPE_F32, 0)


def pack_ple_q4_0(tensor, ple_path: str):
    """per_layer_token_embd (Q5_0, [128, 160003584]) をチャンク単位で Q4_0 (.ple4) に変換"""
    t0 = time.time()
    n_rows = int(tensor.shape[1])
    head_dim = int(tensor.shape[0])
    assert head_dim == 128
    # GGUF Q5_0: 32 elems = 22 bytes -> 1 row (128 elems) = 88 bytes
    # BF16 など他の型も受けるため、1 行のバイト数は実データから求める
    row_bytes_in = tensor.data.nbytes // n_rows
    raw = tensor.data.view(np.uint8).reshape(n_rows, row_bytes_in)
    chunk = 500_000
    print(f"[PLE] converting {n_rows:,} rows (Q5_0 -> Q4_0) to {ple_path} ...", flush=True)
    with open(ple_path, "wb") as f:
        for start in range(0, n_rows, chunk):
            end = min(start + chunk, n_rows)
            # Q5_0 -> F32
            sub_raw = raw[start:end]
            f32 = dequantize(sub_raw, tensor.tensor_type)  # [rows, 128]
            g = f32.reshape(-1, 32)
            amax = np.max(np.abs(g), axis=1, keepdims=True)
            scale = (amax / 7.0).astype(np.float16)
            scale_f32 = np.maximum(scale.astype(np.float32), 1e-8)
            q = np.clip(np.rint(g / scale_f32), -8, 7).astype(np.int32) + 8
            q_u8 = q.astype(np.uint8)
            # Q4_0: low 16 elems in low nibble, high 16 elems in high nibble (llama.cpp 互換)
            packed = (q_u8[:, 0:16] | (q_u8[:, 16:32] << 4))
            d_u8 = scale.view(np.uint8).reshape(-1, 2)
            out = np.concatenate([d_u8, packed], axis=1)  # [N_grp, 18]
            f.write(np.ascontiguousarray(out).tobytes())
            if (start // chunk) % 40 == 0:
                print(f"  PLE {end:,}/{n_rows:,} ({100.0*end/n_rows:.1f}%) {time.time()-t0:.1f}s", flush=True)
    print(f"[PLE] done in {time.time()-t0:.1f}s ({os.path.getsize(ple_path)/(1024**3):.2f} GiB)", flush=True)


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
    os.makedirs(out_dir, exist_ok=True)
    tok_field = reader.fields.get("tokenizer.ggml.tokens")
    if tok_field is None:
        print("[TOK] tokenizer.ggml.tokens not found in GGUF", flush=True)
        return
    tokens = tok_field.contents()
    ttype_field = reader.fields.get("tokenizer.ggml.token_type")
    ttypes = ttype_field.contents() if ttype_field is not None else [1] * len(tokens)
    u2b = _gpt2_unicode_to_bytes()

    vocab_path = os.path.join(out_dir, "tiktoken.model")
    added = {}
    n_base = 0
    with open(vocab_path, "w", encoding="utf-8", newline="\n") as f:
        for tid, (tok, tt) in enumerate(zip(tokens, ttypes)):
            s = tok.decode("utf-8", errors="replace") if isinstance(tok, (bytes, bytearray)) else str(tok)
            if int(tt) == 3:  # CONTROL / special token
                added[str(tid)] = {"content": s, "special": True}
            else:
                raw = bytes(u2b[ch] for ch in s) if all(ch in u2b for ch in s) else s.encode("utf-8")
                f.write(f"{base64.b64encode(raw).decode('ascii')} {tid}\n")
                n_base += 1
    cfg_path = os.path.join(out_dir, "tokenizer_config.json")
    with open(cfg_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"added_tokens_decoder": added}, f, ensure_ascii=False, indent=2)
    print(f"[TOK] exported {n_base:,} base tokens + {len(added)} special tokens -> {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, nargs="+", help="GGUF (分割ファイルは全部並べる。メタデータは 1 つ目から読む)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ple-out", default=None)
    ap.add_argument("--export-tokenizer", default=None, help="GGUF から tiktoken.model / tokenizer_config.json を抽出する出力先ディレクトリ")
    ap.add_argument("--skip-ple", action="store_true")
    ap.add_argument("--max-layers", type=int, default=40)
    ap.add_argument("--lloyd-max", action="store_true", help="Gaussian Lloyd-Max 最適 8/16 レベル量子化 (Q3H_LM128 / Q4H_LM64)")
    ap.add_argument("--down-q4-layers", default="", help="ffn_down_exps を Q4H 化する層範囲 (例: 0-7,16-39)")
    args = ap.parse_args()

    down_q4_layers = set()
    if args.down_q4_layers:
        for part in args.down_q4_layers.split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-", 1)
                down_q4_layers.update(range(int(a), int(b) + 1))
            elif part:
                down_q4_layers.add(int(part))

    t0 = time.time()
    torch.set_num_threads(12)
    readers = [GGUFReader(p) for p in args.gguf]
    r = readers[0]
    all_tensors = [t for rd in readers for t in rd.tensors]
    if args.export_tokenizer:
        export_tokenizer_from_gguf(r, args.export_tokenizer)
        if not args.out:
            return
    if not args.out:
        ap.error("--out is required unless only --export-tokenizer is specified")

    def gf(k, default=0):
        return r.fields[k].contents() if k in r.fields else default

    n_layer = min(int(gf("qwen4exp.block_count", 40)), args.max_layers)
    ple_mult = [int(x) for x in gf("qwen4exp.ple.layer_multipliers", [0, 0, 0])]
    while len(ple_mult) < 4:
        ple_mult.append(0)
    ple_offs = [int(x) for x in gf("qwen4exp.ple.head_offsets", [0]*16)]
    ple_voc  = [int(x) for x in gf("qwen4exp.ple.head_vocab_sizes", [0]*16)]

    # 対象テンソルを絞り込み
    selected = []
    ple_tensor = None
    for t in all_tensors:
        if t.name == "per_layer_token_embd.weight":
            ple_tensor = t
            continue
        if t.name.startswith("blk."):
            il = int(t.name.split(".")[1])
            if il >= n_layer:
                continue
        selected.append(t)

    if ple_tensor is not None and args.ple_out and not args.skip_ple:
        pack_ple_q4_0(ple_tensor, args.ple_out)

    n_tensors = len(selected)
    # ヘッダ構造体フォーマット (pipe2_format.h の Pipe2Header と完全一致)
    # 12 uint32, 2 float, 15 uint32, 3 uint32 reserved, 4 uint64, 16 uint32, 16 uint32
    hdr_fmt = "<11I2f16I3I4Q16I16I"
    entry_fmt = "<64sII4QQQII"
    hdr_size = struct.calcsize(hdr_fmt)
    entry_size = struct.calcsize(entry_fmt)
    data_start = ((hdr_size + entry_size * n_tensors + ALIGN - 1) // ALIGN) * ALIGN

    print(f"[PACK] {n_tensors} tensors (layers={n_layer}), header={hdr_size}B, entry={entry_size}B, data_start={data_start}B", flush=True)

    entries = []
    gpu_bytes = 0
    host_bytes = 0

    with open(args.out, "wb") as f:
        f.seek(data_start)
        cur_off = 0
        for idx, t in enumerate(selected):
            dtype, is_host = decide_dtype(t.name, tuple(int(x) for x in t.shape), lloyd_max=args.lloyd_max, down_q4_layers=down_q4_layers)
            # GGUF shape is [ne0 (fastest), ne1, ne2, ne3]
            shape = [int(x) for x in t.shape]
            # dequantize returns shape reversed for numpy (ne_last, ..., ne0)
            w_np = dequantize(t.data, t.tensor_type)
            if dtype == DTYPE_Q3H_G128:
                blob = quantize_q3h_g128(w_np)
            elif dtype == DTYPE_Q3H_LM128:
                blob = quantize_q3h_lm128(w_np)
            elif dtype == DTYPE_Q4H_G64:
                blob = quantize_q4h_g64(w_np)
            elif dtype == DTYPE_Q4H_LM64:
                blob = quantize_q4h_lm64(w_np)
            elif dtype == DTYPE_BF16:
                blob = to_bf16_bytes(w_np)
            elif dtype == DTYPE_F32:
                blob = to_f32_bytes(w_np)
            else:
                raise ValueError(dtype)

            f.write(blob)
            nbytes = len(blob)
            pad = (ALIGN - (nbytes % ALIGN)) % ALIGN
            if pad:
                f.write(b"\x00" * pad)

            sh4 = shape + [1] * (4 - len(shape))
            entries.append((t.name, dtype, len(shape), sh4, cur_off, nbytes, is_host))
            cur_off += nbytes + pad
            if is_host:
                host_bytes += nbytes
            else:
                gpu_bytes += nbytes

            if (idx + 1) % 50 == 0 or idx + 1 == n_tensors:
                print(f"  [{idx+1:3d}/{n_tensors}] {t.name:36s} dtype={dtype} GPU={gpu_bytes/(1024**3):.2f}GiB Host={host_bytes/(1024**3):.2f}GiB ({time.time()-t0:.1f}s)", flush=True)

        # ヘッダとインデックスを先頭に書き込む
        f.seek(0)
        hdr = struct.pack(
            hdr_fmt,
            PIPE2_MAGIC, PIPE2_VERSION,
            n_layer,
            int(gf("qwen4exp.embedding_length", 2048)),
            248320,
            int(gf("qwen4exp.hyper_connection.count", 4)),
            int(gf("qwen4exp.hyper_connection.low_rank", 256)),
            int(gf("qwen4exp.attention.head_count", 16)),
            int(gf("qwen4exp.attention.head_count_kv", 2)),
            256,
            int(gf("qwen4exp.rope.dimension_count", 64)),
            float(gf("qwen4exp.rope.freq_base", 1e7)),
            float(gf("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)),
            int(gf("qwen4exp.expert_count", 256)),
            int(gf("qwen4exp.expert_used_count", 8)),
            int(gf("qwen4exp.expert_feed_forward_length", 512)),
            int(gf("qwen4exp.expert_shared_feed_forward_length", 512)),
            int(gf("qwen4exp.ssm.conv_kernel", 4)),
            int(gf("qwen4exp.ssm.state_size", 128)),
            int(gf("qwen4exp.ssm.group_count", 16)),
            int(gf("qwen4exp.ssm.time_step_rank", 32)),
            int(gf("qwen4exp.ssm.inner_size", 4096)),
            1,  # ple_layer
            int(gf("qwen4exp.ple.ngram_size", 3)),
            int(gf("qwen4exp.ple.heads_per_ngram", 8)),
            int(gf("qwen4exp.embedding_length_per_layer_input", 128)),
            int(gf("qwen4exp.ple.conv_kernel", 4)),
            int(gf("qwen4exp.ple.eos_token_id", 248044)),
            n_tensors,
            0, 0, 0,
            *ple_mult,
            *ple_offs,
            *ple_voc,
        )
        f.write(hdr)
        for name, dtype, ndim, sh4, off, nb, is_host in entries:
            nb_name = name.encode("utf-8")[:63]
            f.write(struct.pack(entry_fmt, nb_name, dtype, ndim, sh4[0], sh4[1], sh4[2], sh4[3], off, nb, is_host, 0))

    print(f"[PACK] DONE in {time.time()-t0:.1f}s | GPU={gpu_bytes/(1024**3):.2f} GiB | Host={host_bytes/(1024**3):.2f} GiB -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
