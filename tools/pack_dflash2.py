"""
DFlash2 (dflash2-Qwen4-35B-A3B-Q8_0.gguf) -> .pipe2df 変換器
- 2D 線形層 (K % 256 == 0) を Hadamard H256 + Q4H_G64 (4.25 bit) 圧縮
  (754 MiB -> ~140 MiB に約 81% 削減し、K-tiled Batched GEMM で超高速化)
- 1D norm / conv_base は F32 維持
"""
import argparse
import os
import struct
import sys
import time
import numpy as np
import torch

from gguf import GGUFReader, dequantize

DF2_MAGIC = 0x32464450  # "PDF2"
ALIGN = 256


def make_hadamard_128() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / (128.0 ** 0.5)


H128 = make_hadamard_128()


def quantize_q8h_g64(w_np: np.ndarray) -> bytes:
    w = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32))
    orig_shape = w.shape
    w = torch.matmul(w.reshape(-1, 128), H128).reshape(orig_shape)
    g = w.reshape(-1, 64)
    amax = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = (amax / 127.0).to(torch.float16)
    q = torch.round(g / scale.to(torch.float32).clamp(min=1e-8)).clamp(-127, 127).to(torch.int8)
    out = np.empty((g.shape[0], 66), dtype=np.uint8)
    out[:, 0:2] = scale.numpy().view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.numpy().view(np.uint8)
    return out.tobytes()


def quantize_q4h_g64(w_np: np.ndarray) -> bytes:
    w = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32))
    orig_shape = w.shape
    w = torch.matmul(w.reshape(-1, 128), H128).reshape(orig_shape)
    g = w.reshape(-1, 64)
    amax = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = (amax / 7.0).to(torch.float16)
    scale_f32 = scale.to(torch.float32).clamp(min=1e-8)
    q = torch.round(g / scale_f32).clamp(-8, 7).to(torch.int32) + 8
    q_u8 = q.to(torch.uint8).numpy()
    packed = (q_u8[:, 0::2] | (q_u8[:, 1::2] << 4))
    d_u8 = scale.numpy().view(np.uint8).reshape(-1, 2)
    out = np.concatenate([d_u8, packed], axis=1)
    return np.ascontiguousarray(out).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--q8", action="store_true", help="2D 重みを Q8H_G64 (dtype 3) で保存")
    args = ap.parse_args()

    t0 = time.time()
    r = GGUFReader(args.gguf)

    def gf(k, default=0):
        return r.fields[k].contents() if k in r.fields else default

    target_layers = [int(x) for x in gf("dflash.target_layers", [20, 24, 28, 32, 36])]
    n_tensors = len(r.tensors)
    hdr_fmt = "<16I2f8I"
    entry_fmt = "<64sII4QQQ"
    hdr_size = struct.calcsize(hdr_fmt)
    entry_size = struct.calcsize(entry_fmt)
    data_start = ((hdr_size + entry_size * n_tensors + ALIGN - 1) // ALIGN) * ALIGN

    tl8 = target_layers + [0] * (8 - len(target_layers))
    entries = []
    tot_bytes = 0

    with open(args.out, "wb") as f:
        f.seek(data_start)
        cur_off = 0
        for t in r.tensors:
            w_np = dequantize(t.data, t.tensor_type)
            shape = [int(x) for x in t.shape]
            if len(shape) == 1 or "conv_base" in t.name or "norm" in t.name:
                dtype = 0  # F32
                blob = np.ascontiguousarray(w_np, dtype=np.float32).tobytes()
            elif w_np.ndim == 2 and (w_np.shape[-1] % 256 == 0):
                if args.q8:
                    dtype = 3  # Q8H_G64
                    blob = quantize_q8h_g64(w_np)
                else:
                    dtype = 2  # Q4H_G64
                    blob = quantize_q4h_g64(w_np)
            else:
                dtype = 1  # BF16
                blob = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32)).to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            f.write(blob)
            nb = len(blob)
            pad = (ALIGN - (nb % ALIGN)) % ALIGN
            if pad:
                f.write(b"\x00" * pad)
            sh4 = shape + [1] * (4 - len(shape))
            entries.append((t.name, dtype, len(shape), sh4, cur_off, nb))
            cur_off += nb + pad
            tot_bytes += nb

        f.seek(0)
        hdr = struct.pack(
            hdr_fmt,
            DF2_MAGIC,
            int(gf("dflash.block_count", 5)),
            int(gf("dflash.embedding_length", 2048)),
            int(gf("dflash.feed_forward_length", 6144)),
            int(gf("dflash.attention.head_count", 16)),
            int(gf("dflash.attention.head_count_kv", 2)),
            int(gf("dflash.attention.key_length", 128)),
            int(gf("dflash.rope.dimension_count", 128)),
            int(gf("dflash.block_size", 8)),
            int(gf("dflash.conv_kernel_size", 2)),
            int(gf("dflash.conv_group_size", 16)),
            int(gf("dflash.selector_rank", 256)),
            int(gf("dflash.selector_top_k", 16)),
            len(target_layers),
            n_tensors,
            248077,  # mask_token_id
            float(gf("dflash.rope.freq_base", 1e7)),
            float(gf("dflash.attention.layer_norm_rms_epsilon", 1e-6)),
            *tl8,
        )
        f.write(hdr)
        for name, dtype, ndim, sh4, off, nb in entries:
            f.write(struct.pack(entry_fmt, name.encode("utf-8")[:63], dtype, ndim, sh4[0], sh4[1], sh4[2], sh4[3], off, nb))

    print(f"[DF2] DONE in {time.time()-t0:.1f}s | {n_tensors} tensors | {tot_bytes/(1024**2):.1f} MiB -> {args.out}")


if __name__ == "__main__":
    main()
