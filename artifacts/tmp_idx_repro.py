import numpy as np
import torch
import torch4ms
import mindspore as ms


def _to_np(x):
    if isinstance(x, torch4ms.tensor.Tensor):
        return x._elem.asnumpy()
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


with torch4ms.default_env():
    a = torch.tensor([[2.0], [2.0], [2.0], [0.0]])
    b = torch.tensor([0, 1, 1, 1])
    idx = b == 0
    print("types:", type(a), type(b), type(idx), "idx dtype:", getattr(idx, "dtype", None))
    print("a np:", _to_np(a).reshape(-1).tolist())
    print("idx np:", _to_np(idx).reshape(-1).tolist())
    out = a[idx]
    print("out type:", type(out), "shape:", tuple(getattr(out, "shape", ())))
    print("out np:", _to_np(out).reshape(-1).tolist())

    env = torch4ms.default_env()
    b_ms = torch4ms.tensor.Tensor(ms.Tensor(np.array([0, 1, 1, 1], dtype=np.int64)), env)
    idx_mixed = b_ms == 0
    print("mixed idx type:", type(idx_mixed), "dtype:", getattr(idx_mixed, "dtype", None))
    print("mixed idx np:", _to_np(idx_mixed).reshape(-1).tolist())
    if hasattr(idx_mixed, "_elem"):
        print("mixed idx _elem dtype:", idx_mixed._elem.dtype, "np:", idx_mixed._elem.asnumpy().reshape(-1).tolist())
    out_mixed = a[idx_mixed]
    print("out mixed type:", type(out_mixed), "shape:", tuple(getattr(out_mixed, "shape", ())))
    print("out mixed np:", _to_np(out_mixed).reshape(-1).tolist())
