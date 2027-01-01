# PipeEngine 5c164 image support. See THIRD_PARTY.md and notices/Strata.txt.
"""PipeEngine CPU projector for the local Muse Glimmer 1.5 Q8_0 vision GGUF."""

import math
import numpy as np
import torch
import torch.nn.functional as F
import gguf


def grid(w, h):
    if w == h:
        s = max(8, min(32, math.ceil(w / 28)))
        return s, s
    r = w / h
    area = max(64, min(1024, w * h / 784))
    x, y = math.sqrt(area * r), math.sqrt(area / r)
    opts = [
        (max(1, i), max(1, j))
        for i in (int(x), math.ceil(x))
        for j in (int(y), math.ceil(y))
    ]
    return min(
        ((a, b) for a, b in opts if a * b <= 1024),
        default=(1024, 1) if w > h else (1, 1024),
        key=lambda p: (abs(math.log(p[0] / p[1] / r)), -p[0] * p[1]),
    )


@torch.inference_mode()
def project(rgb, path):
    with torch.device("cpu"):
        return _project(rgb, path)


def _project(rgb, path):
    reader = gguf.GGUFReader(str(path), "c")
    ts = {t.name: t for t in reader.tensors}
    if (
        reader.get_field("clip.vision.projector_type").contents() != "muse-glimmer-1.5"
        or len(ts) != 810
    ):
        raise ValueError("unexpected vision model")

    def weight(name):
        t = ts[name]
        if t.tensor_type.name == "F32":
            return torch.from_numpy(t.data.copy())
        if t.tensor_type.name != "Q8_0":
            raise ValueError("unexpected vision weights")
        blocks = t.data.reshape(-1, 34)
        gain = torch.from_numpy(blocks[:, :2].view("<f2")).float()
        return (torch.from_numpy(blocks[:, 2:].view("i1")) * gain).reshape(
            int(t.shape[1]), -1
        )

    def norm(x, key):
        return F.layer_norm(
            x, (1536,), weight(key + ".weight"), weight(key + ".bias"), 1e-5
        )

    def linear(x, key):
        return F.linear(x, weight(key + ".weight"), weight(key + ".bias"))

    w, h = grid(*rgb.size)
    w *= 2
    h *= 2
    pix = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)[None].float()
    pix = (
        F.interpolate(pix, size=(14 * h, 14 * w), mode="bilinear", align_corners=False)
        / 127.5
        - 1
    )
    filt = weight("v.patch_embd.weight") + weight("v.patch_embd.weight.1")
    x = F.conv2d(pix, filt, stride=14)
    pos = weight("v.position_embd.weight").T.reshape(1, 1536, 32, 32)
    x = (
        (x + F.interpolate(pos, size=(h, w), mode="bilinear", align_corners=False))
        .flatten(2)[0]
        .T
    )
    x = norm(x, "v.pre_ln")
    y, xpos = torch.meshgrid(
        torch.arange(1, h + 1), torch.arange(1, w + 1), indexing="ij"
    )
    angle = torch.stack([xpos, y], -1).reshape(1, -1, 2, 1) * 10000.0 ** (
        -torch.arange(24) / 24.0
    )
    c, s = angle.cos(), angle.sin()

    def rotate(z):
        u, v = z.reshape(16, -1, 2, 24, 2).unbind(-1)
        return torch.stack((u * c - v * s, u * s + v * c), -1).reshape(1, 16, -1, 96)

    for i in range(50):
        key = f"v.blk.{i}."
        a = norm(x, key + "ln1")
        q, k, v = [
            linear(a, key + "attn_" + t).reshape(-1, 16, 96).transpose(0, 1)
            for t in "qkv"
        ]
        att = F.scaled_dot_product_attention(rotate(q), rotate(k), v[None])
        x = x + linear(att[0].transpose(0, 1).reshape(-1, 1536), key + "attn_out")
        a = linear(norm(x, key + "ln2"), key + "ffn_up")
        x = x + linear(F.gelu(a), key + "ffn_down")
    x = norm(x, "v.post_ln").reshape(h // 2, 2, w // 2, 2, 1536)
    x = x.permute(0, 2, 4, 1, 3).reshape(-1, 6144)
    for i in range(3):
        x = F.linear(x, weight(f"mm.{i}.weight"))
        if i < 2:
            x = F.gelu(x)
    x = F.rms_norm(x, (6656,), eps=1e-5)
    if not torch.isfinite(x).all():
        raise ValueError("invalid vision features")
    return x.bfloat16().view(torch.uint16).numpy().copy()
