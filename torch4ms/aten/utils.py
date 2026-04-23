import mindspore
import torch

PT2MS_DTYPE_MAP = {
    torch.bool: mindspore.bool_,
    torch.int8: mindspore.int8,
    torch.int16: mindspore.int16,
    torch.int32: mindspore.int32,
    torch.int64: mindspore.int64,
    torch.long: mindspore.int64,
    torch.uint8: mindspore.uint8,
    torch.bfloat16: mindspore.bfloat16,
    torch.half: mindspore.float16,
    torch.float16: mindspore.float16,
    torch.float32: mindspore.float32,
    torch.float64: mindspore.float64,
    torch.double: mindspore.double,
    torch.complex64: mindspore.complex64,
    torch.complex128: mindspore.complex128,
    None: None,
}
torch_float8_e4m3fn = getattr(torch, "float8_e4m3fn", None)
torch_float8_e5m2 = getattr(torch, "float8_e5m2", None)
ms_float8_e4m3fn = getattr(mindspore, "float8_e4m3fn", None)
ms_float8_e5m2 = getattr(mindspore, "float8_e5m2", None)
if torch_float8_e4m3fn is not None and ms_float8_e4m3fn is not None:
    PT2MS_DTYPE_MAP[torch_float8_e4m3fn] = ms_float8_e4m3fn
if torch_float8_e5m2 is not None and ms_float8_e5m2 is not None:
    PT2MS_DTYPE_MAP[torch_float8_e5m2] = ms_float8_e5m2
torch_uint16 = getattr(torch, "uint16", None)
torch_uint32 = getattr(torch, "uint32", None)
torch_uint64 = getattr(torch, "uint64", None)
if torch_uint16 is not None:
    PT2MS_DTYPE_MAP[torch_uint16] = mindspore.uint16
if torch_uint32 is not None:
    PT2MS_DTYPE_MAP[torch_uint32] = mindspore.uint32
if torch_uint64 is not None:
    PT2MS_DTYPE_MAP[torch_uint64] = mindspore.uint64

MS2PT_DTYPE_MAP = {v: k for k, v in PT2MS_DTYPE_MAP.items()}

def ms2pt_dtype(ms_dtype):
    return MS2PT_DTYPE_MAP[ms_dtype]

def pt2ms_dtype(pt_dtype):
    return PT2MS_DTYPE_MAP[pt_dtype]
