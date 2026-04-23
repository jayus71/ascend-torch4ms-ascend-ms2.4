import torch
import torch4ms
from torch4ms.ops.mtorch import tensor_scatter_

env = torch4ms.default_env()
with env:
    x = torch.zeros((2, 5, 3), dtype=torch.int64)
    idx = torch.tensor([[0, 1, 2, 1, 0], [2, 1, 0, 2, 1]], dtype=torch.int64)
    y = tensor_scatter_(x, 2, idx.unsqueeze(-1), 1)
    print('same', y is x)
    print('x00', x[0,0,:], 'x01', x[0,1,:])
