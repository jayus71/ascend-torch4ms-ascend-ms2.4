import mindspore as ms
from mindspore import ops

v = ms.Tensor(1, ms.int64)
a = ops.fill(ms.int64, (2,3,1), v)
b = ops.fill(ms.int64, (2,3,1), 1)
print('a', a)
print('b', b)
