import torch
import torch4ms

env = torch4ms.default_env()
with env:
    x = torch.zeros((2, 5, 3), dtype=torch.int64)
    idx = torch.tensor([[0, 1, 2, 1, 0], [2, 1, 0, 2, 1]], dtype=torch.int64)
    x.scatter_(2, idx.unsqueeze(-1), 1)
    print('x00', x[0,0,:])
    print('x01', x[0,1,:])
    print('x10', x[1,0,:])
    nz = torch.nonzero(x)
    print('nz_shape', nz.shape)
    print('nz_head', nz[:10])
