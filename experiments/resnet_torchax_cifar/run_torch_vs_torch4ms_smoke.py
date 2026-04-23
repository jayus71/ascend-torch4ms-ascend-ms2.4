#!/usr/bin/env python3
"""依次运行纯 PyTorch 与 torch4ms 的 ResNet CIFAR smoke，打印指标对比并可选跑 checkpoint diff。

默认与两个 train 脚本一致：50 train 步、完整验证集（--val-steps>0 可截断）。
在仓库根目录或本目录下执行均可；需已安装对应依赖（torch4ms 路径要 MindSpore）。"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent

_SUMMARY_TRAIN = re.compile(
    r"\[summary\] train_steps=(\d+), train_loss=([\d.]+), train_acc=([\d.]+)"
)
_SUMMARY_VAL = re.compile(
    r"\[summary\] val_batches=(\d+), val_limit=(-?\d+), val_samples=(\d+), val_loss=([\d.]+), val_acc=([\d.]+)"
)
_SUMMARY_VAL_LEGACY = re.compile(
    r"\[summary\] val_steps=(\d+), val_samples=(\d+), val_loss=([\d.]+), val_acc=([\d.]+)"
)


def _run(cmd: list[str]) -> str:
    print("+ " + " ".join(cmd), flush=True)
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    print(proc.stdout, end="", flush=True)
    return proc.stdout


def _parse_metrics(text: str) -> dict:
    out: dict = {}
    m = _SUMMARY_TRAIN.search(text)
    if m:
        out["train_steps"] = int(m.group(1))
        out["train_loss"] = float(m.group(2))
        out["train_acc"] = float(m.group(3))
    v = _SUMMARY_VAL.search(text)
    if v:
        out["val_batches"] = int(v.group(1))
        out["val_limit"] = int(v.group(2))
        out["val_samples"] = int(v.group(3))
        out["val_loss"] = float(v.group(4))
        out["val_acc"] = float(v.group(5))
    else:
        leg = _SUMMARY_VAL_LEGACY.search(text)
        if leg:
            out["val_steps"] = int(leg.group(1))
            out["val_samples"] = int(leg.group(2))
            out["val_loss"] = float(leg.group(3))
            out["val_acc"] = float(leg.group(4))
    return out


def _fmt_diff(a: float | None, b: float | None) -> str:
    if a is None or b is None:
        return "n/a"
    return f"{abs(a - b):.6e}"


def main() -> None:
    ap = argparse.ArgumentParser(description="PyTorch vs torch4ms ResNet CIFAR smoke + 对比")
    ap.add_argument("--data-root", default=str(_ROOT / "data"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--train-steps", type=int, default=50)
    ap.add_argument(
        "--val-steps",
        type=int,
        default=0,
        help="<=0 为完整验证集，与 train 脚本一致",
    )
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--pytorch-device", default="auto")
    ap.add_argument("--torchax-device", default="ascend")
    ap.add_argument("--torchax-pynative", action="store_true")
    ap.add_argument("--torchax-device-id", type=int, default=0)
    ap.add_argument("--use-fake-data", action="store_true")
    ap.add_argument("--download-cifar", action="store_true")
    ap.add_argument("--skip-pytorch", action="store_true")
    ap.add_argument("--skip-torch4ms", action="store_true")
    ap.add_argument("--skip-compare", action="store_true")
    ap.add_argument("--compare-topk", type=int, default=8)
    args = ap.parse_args()

    py = sys.executable
    common: list[str] = [
        "--data-root",
        args.data_root,
        "--batch-size",
        str(args.batch_size),
        "--train-steps",
        str(args.train_steps),
        "--val-steps",
        str(args.val_steps),
        "--lr",
        str(args.lr),
        "--num-workers",
        str(args.num_workers),
    ]
    if args.use_fake_data:
        common.append("--use-fake-data")
    if args.download_cifar:
        common.append("--download-cifar")

    ckpt_pt = _ROOT / "output" / "resnet18_cifar_pytorch_smoke.pt"
    ckpt_t4 = _ROOT / "output" / "resnet18_cifar_torchax_smoke.pt"

    metrics_pt: dict = {}
    metrics_t4: dict = {}

    if not args.skip_pytorch:
        metrics_pt = _parse_metrics(
            _run([py, str(_ROOT / "train_resnet_cifar_pytorch.py"), "--device", args.pytorch_device] + common)
        )
    if not args.skip_torch4ms:
        t4_cmd = [
            py,
            str(_ROOT / "train_resnet_cifar_torchax.py"),
            "--device",
            args.torchax_device,
            "--device-id",
            str(args.torchax_device_id),
        ] + common
        if args.torchax_pynative:
            t4_cmd.append("--pynative")
        metrics_t4 = _parse_metrics(_run(t4_cmd))

    print("\n========== 指标对比（[summary]） ==========", flush=True)
    if metrics_pt and metrics_t4:
        tl_p, tl_t = metrics_pt.get("train_loss"), metrics_t4.get("train_loss")
        ta_p, ta_t = metrics_pt.get("train_acc"), metrics_t4.get("train_acc")
        vl_p, vl_t = metrics_pt.get("val_loss"), metrics_t4.get("val_loss")
        va_p, va_t = metrics_pt.get("val_acc"), metrics_t4.get("val_acc")
        print(f"  train_loss:  pytorch={tl_p}  torch4ms={tl_t}  |delta|={_fmt_diff(tl_p, tl_t)}")
        print(f"  train_acc:   pytorch={ta_p}  torch4ms={ta_t}  |delta|={_fmt_diff(ta_p, ta_t)}")
        print(f"  val_loss:    pytorch={vl_p}  torch4ms={vl_t}  |delta|={_fmt_diff(vl_p, vl_t)}")
        print(f"  val_acc:     pytorch={va_p}  torch4ms={va_t}  |delta|={_fmt_diff(va_p, va_t)}")
    elif metrics_pt:
        print("  仅 PyTorch:", metrics_pt)
    elif metrics_t4:
        print("  仅 torch4ms:", metrics_t4)
    print("==========================================\n", flush=True)

    if args.skip_compare or args.skip_pytorch or args.skip_torch4ms:
        return
    if not ckpt_pt.is_file() or not ckpt_t4.is_file():
        print("[warn] 缺少 checkpoint，跳过 compare_checkpoints", flush=True)
        return
    _run(
        [
            py,
            str(_ROOT / "compare_checkpoints.py"),
            "--ckpt-a",
            str(ckpt_pt),
            "--ckpt-b",
            str(ckpt_t4),
            "--topk",
            str(args.compare_topk),
        ]
    )


if __name__ == "__main__":
    main()
