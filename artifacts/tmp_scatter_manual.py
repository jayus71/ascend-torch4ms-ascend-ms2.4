import torch
import mindspore as ms
from mindspore import ops as mops
import torch4ms

env = torch4ms.default_env()
with env:
    x = torch.zeros((2, 5, 3), dtype=torch.int64)
    idx_t = torch.tensor([[0, 1, 2, 1, 0], [2, 1, 0, 2, 1]], dtype=torch.int64).unsqueeze(-1)

    base = x._elem
    idx = ms.Tensor(idx_t.detach().cpu().numpy())
    if idx.dtype != ms.int64:
        idx = mops.cast(idx, ms.int64)
    src = ms.Tensor(1)
    src_ms = mops.fill(base.dtype, tuple(int(s) for s in idx.shape), src)
    if src_ms.dtype != base.dtype:
        src_ms = mops.cast(src_ms, base.dtype)
    out = mops.scatter(base, 2, idx, src_ms)
    print('out00', out[0,0,:])
    print('out01', out[0,1,:])
