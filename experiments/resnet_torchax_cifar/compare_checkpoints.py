#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import Dict, List

import torch


def _load_state_dict(ckpt_path: Path):
    obj = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"]
    return obj


def _tensor_stats(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    a64 = a.detach().to(torch.float64)
    b64 = b.detach().to(torch.float64)
    diff = a64 - b64
    abs_diff = diff.abs()
    a_flat = a64.reshape(-1)
    b_flat = b64.reshape(-1)
    diff_flat = diff.reshape(-1)
    l2_diff = torch.linalg.vector_norm(diff_flat).item()
    l2_a = torch.linalg.vector_norm(a_flat).item()
    l2_b = torch.linalg.vector_norm(b_flat).item()
    denom = max(l2_a, l2_b, 1e-12)
    rel_l2 = l2_diff / denom
    dot = torch.dot(a_flat, b_flat).item()
    cosine = dot / max(l2_a * l2_b, 1e-12)
    return {
        "numel": float(a.numel()),
        "max_abs": abs_diff.max().item(),
        "mean_abs": abs_diff.mean().item(),
        "l2_diff": l2_diff,
        "rel_l2": rel_l2,
        "cosine": cosine,
    }


def _should_skip_key(key: str, skip_num_batches_tracked: bool) -> bool:
    if skip_num_batches_tracked and key.endswith("num_batches_tracked"):
        return True
    return False


def compare(ckpt_a: Path, ckpt_b: Path, topk: int, skip_num_batches_tracked: bool = True):
    sd_a = _load_state_dict(ckpt_a)
    sd_b = _load_state_dict(ckpt_b)
    if not isinstance(sd_a, dict) or not isinstance(sd_b, dict):
        raise TypeError("checkpoint中未找到可比较的state_dict(dict)")

    keys_a = set(sd_a.keys())
    keys_b = set(sd_b.keys())
    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)
    common = sorted(keys_a & keys_b)

    print(f"[info] ckpt_a={ckpt_a}")
    print(f"[info] ckpt_b={ckpt_b}")
    print(f"[info] keys_a={len(keys_a)}, keys_b={len(keys_b)}, common={len(common)}")
    print(f"[info] only_in_a={len(only_a)}, only_in_b={len(only_b)}")
    if only_a:
        print("[keys] only_in_a:")
        for k in only_a:
            print(f"  - {k}")
    if only_b:
        print("[keys] only_in_b:")
        for k in only_b:
            print(f"  - {k}")

    shape_mismatch = []
    dtype_mismatch = []
    param_stats: Dict[str, Dict[str, float]] = {}

    sum_abs = 0.0
    total_numel = 0.0
    global_max = 0.0
    sum_abs_no_track = 0.0
    total_numel_no_track = 0.0
    global_max_no_track = 0.0
    skipped_keys: List[str] = []

    for k in common:
        va = sd_a[k]
        vb = sd_b[k]
        if not isinstance(va, torch.Tensor) or not isinstance(vb, torch.Tensor):
            continue
        if tuple(va.shape) != tuple(vb.shape):
            shape_mismatch.append((k, tuple(va.shape), tuple(vb.shape)))
            continue
        if va.dtype != vb.dtype:
            dtype_mismatch.append((k, str(va.dtype), str(vb.dtype)))

        st = _tensor_stats(va, vb)
        param_stats[k] = st
        sum_abs += st["mean_abs"] * st["numel"]
        total_numel += st["numel"]
        global_max = max(global_max, st["max_abs"])
        if _should_skip_key(k, skip_num_batches_tracked):
            skipped_keys.append(k)
            continue
        sum_abs_no_track += st["mean_abs"] * st["numel"]
        total_numel_no_track += st["numel"]
        global_max_no_track = max(global_max_no_track, st["max_abs"])

    print(f"[info] comparable_tensors={len(param_stats)}")
    print(f"[info] shape_mismatch={len(shape_mismatch)}, dtype_mismatch={len(dtype_mismatch)}")
    if shape_mismatch:
        print("[shape_mismatch]")
        for k, sa, sb in shape_mismatch:
            print(f"  - {k}: {sa} vs {sb}")
    if dtype_mismatch:
        print("[dtype_mismatch]")
        for k, da, db in dtype_mismatch:
            print(f"  - {k}: {da} vs {db}")

    if total_numel == 0:
        print("[summary] 没有可比较的同shape tensor")
        return

    global_mean_abs = sum_abs / total_numel
    print(
        "[summary] "
        f"global_mean_abs={global_mean_abs:.8e}, "
        f"global_max_abs={global_max:.8e}, "
        f"total_numel={int(total_numel)}"
    )
    if skip_num_batches_tracked and total_numel_no_track > 0:
        gmean_nt = sum_abs_no_track / total_numel_no_track
        print(
            "[summary] excluding *num_batches_tracked: "
            f"global_mean_abs={gmean_nt:.8e}, global_max_abs={global_max_no_track:.8e}, "
            f"total_numel={int(total_numel_no_track)}, skipped_tensors={len(skipped_keys)}"
        )

    ranked = [(k, v) for k, v in param_stats.items() if not _should_skip_key(k, skip_num_batches_tracked)]
    if not ranked:
        ranked = list(param_stats.items())

    top_max = sorted(ranked, key=lambda x: x[1]["max_abs"], reverse=True)[:topk]
    top_rel = sorted(ranked, key=lambda x: x[1]["rel_l2"], reverse=True)[:topk]

    print(f"[top{topk}] by max_abs")
    for k, st in top_max:
        print(
            f"  - {k}: "
            f"max_abs={st['max_abs']:.8e}, mean_abs={st['mean_abs']:.8e}, "
            f"rel_l2={st['rel_l2']:.8e}, cosine={st['cosine']:.8f}"
        )

    print(f"[top{topk}] by rel_l2")
    for k, st in top_rel:
        print(
            f"  - {k}: "
            f"rel_l2={st['rel_l2']:.8e}, l2_diff={st['l2_diff']:.8e}, "
            f"max_abs={st['max_abs']:.8e}, cosine={st['cosine']:.8f}"
        )


def main():
    p = argparse.ArgumentParser(description="Compare two model checkpoints")
    p.add_argument("--ckpt-a", type=Path, required=True, help="path to checkpoint A")
    p.add_argument("--ckpt-b", type=Path, required=True, help="path to checkpoint B")
    p.add_argument("--topk", type=int, default=10, help="show top-k differing parameters")
    p.add_argument(
        "--include-num-batches-tracked",
        action="store_true",
        help="将 num_batches_tracked 纳入全局统计与 top-k（默认排除，避免 BN 计数差掩盖真实权重差异）",
    )
    args = p.parse_args()
    compare(
        args.ckpt_a,
        args.ckpt_b,
        args.topk,
        skip_num_batches_tracked=not args.include_num_batches_tracked,
    )


if __name__ == "__main__":
    main()
