"""Read standard MUSE Q2_0 blocks without modifying the installed gguf package."""
from enum import IntEnum
import importlib.util


def muse_reader():
    import gguf.gguf_reader as base

    types = base.GGMLQuantizationType
    if 42 in base.GGML_QUANT_SIZES:
        if types(42).name != "Q2_0" or base.GGML_QUANT_SIZES[42] != (64, 18):
            raise ValueError("Incompatible GGUF type 42")
        return base

    # PyPI gguf 0.19.0 lacks Q2_0. Keep the extended type table private
    # to this reader. Each block stores a half scale and 64 two-bit values.
    spec = importlib.util.spec_from_file_location("gguf._pipe2_reader", base.__file__)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    reader.GGMLQuantizationType = IntEnum("MuseType", {**{t.name: t.value for t in types}, "Q2_0": 42})
    reader.GGML_QUANT_SIZES = {**base.GGML_QUANT_SIZES, 42: (64, 18)}

    def byte_shape(shape, kind):
        if int(kind) != 42:
            return base.quant_shape_to_byte_shape(shape, types(kind))
        if shape[-1] % 64:
            raise ValueError("Unaligned Q2_0 row")
        return (*shape[:-1], shape[-1] // 64 * 18)

    reader.quant_shape_to_byte_shape = byte_shape
    return reader
