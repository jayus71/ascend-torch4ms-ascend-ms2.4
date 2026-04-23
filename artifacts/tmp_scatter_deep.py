import torch
import torch4ms
from torch4ms import tensor as tmod
from mindspore import ops as mops

env = torch4ms.default_env()
with env:
    x = torch.zeros((2, 5, 3), dtype=torch.int64)
    idx = torch.tensor([[0, 1, 2, 1, 0], [2, 1, 0, 2, 1]], dtype=torch.int64)
    print('types', type(x), type(idx))
    x2 = x.clone()
    x.scatter_(2, idx.unsqueeze(-1), 1)
    print('after scatter_ x00', x[0,0,:], 'x01', x[0,1,:])

    # direct mops.scatter on underlying elem
    xb = x2._elem if isinstance(x2, tmod.Tensor) else x2
    ib = idx.unsqueeze(-1)
    ib = ib._elem if isinstance(ib, tmod.Tensor) else ib
    src = mops.fill(xb.dtype, tuple(int(s) for s in ib.shape), 1)
    out = mops.scatter(xb, 2, ib, src)
    print('direct out00', out[0,0,:], 'out01', out[0,1,:])
