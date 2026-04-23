import numpy as np
import torch
import torch4ms
from ultralytics.utils.tal import TaskAlignedAssigner


def t_sum(x):
    if isinstance(x, torch.Tensor):
        return float(x.sum().item())
    if hasattr(x, "numpy"):
        return float(np.asarray(x.numpy()).sum())
    return float(np.asarray(x).sum())


def main():
    np.random.seed(1)
    b, nmax, na, nc = 2, 3, 189, 3

    xy = np.random.rand(na, 2).astype("float32") * 96
    gtb = np.random.rand(b, nmax, 4).astype("float32") * 96
    gtb[..., 2:] = gtb[..., :2] + np.abs(gtb[..., 2:] - gtb[..., :2]) + 1.0
    mgt = np.ones((b, nmax, 1), dtype="float32")

    ps = np.random.randn(b, na, nc).astype("float32")
    pb = np.random.rand(b, na, 4).astype("float32") * 96
    gl = np.random.randint(0, nc, size=(b, nmax, 1), dtype=np.int64)
    m3 = np.repeat(mgt, na, axis=2).astype("float32")

    a = TaskAlignedAssigner(topk=10, num_classes=nc)
    out = a.select_candidates_in_gts(torch.tensor(xy), torch.tensor(gtb), torch.tensor(mgt))
    print("torch_select_sum", t_sum(out))

    a.bs = b
    a.n_max_boxes = nmax
    am, ov = a.get_box_metrics(
        torch.tensor(ps),
        torch.tensor(pb),
        torch.tensor(gl),
        torch.tensor(gtb),
        torch.tensor(m3),
    )
    print("torch_align_sum", t_sum(am))
    print("torch_overlap_sum", t_sum(ov))

    env = torch4ms.default_env()
    env.__enter__()
    try:
        a2 = TaskAlignedAssigner(topk=10, num_classes=nc)
        out2 = a2.select_candidates_in_gts(torch.tensor(xy), torch.tensor(gtb), torch.tensor(mgt))
        print("t4ms_select_sum", t_sum(out2))

        a2.bs = b
        a2.n_max_boxes = nmax
        am2, ov2 = a2.get_box_metrics(
            torch.tensor(ps),
            torch.tensor(pb),
            torch.tensor(gl),
            torch.tensor(gtb),
            torch.tensor(m3),
        )
        print("t4ms_align_sum", t_sum(am2))
        print("t4ms_overlap_sum", t_sum(ov2))

        # full assigner output fg mask
        out_full = a2(
            torch.tensor(ps),
            torch.tensor(pb),
            torch.tensor(xy),
            torch.tensor(gl),
            torch.tensor(gtb),
            torch.tensor(mgt),
        )
        fg_mask = out_full[3]
        print("t4ms_full_fg_sum", t_sum(fg_mask))
    finally:
        env.__exit__(None, None, None)


if __name__ == "__main__":
    main()
