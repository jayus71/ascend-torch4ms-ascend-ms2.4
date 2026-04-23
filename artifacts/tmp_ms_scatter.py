import mindspore as ms
from mindspore import ops

x = ms.Tensor([[ [0,0,0],[0,0,0] ]], ms.int64)
idx = ms.Tensor([[[0],[2]]], ms.int64)
src = ms.Tensor([[[1],[1]]], ms.int64)
out = ops.scatter(x, 2, idx, src)
print('out', out)
