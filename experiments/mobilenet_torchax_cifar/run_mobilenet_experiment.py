#!/usr/bin/env python3
import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import mindspore as ms
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms
from torchvision.datasets import CIFAR10

import torch4ms
from torch4ms.autograd.ms_autograd_function import extract_and_wrap_loss_fn
from torch4ms.ms_config import set_ms_config
from torch4ms.optim import Torch4msOptimizer
from torch4ms.tensor import OperatorNotFound, _name_of_func


_EXPERIMENT_DIR = Path(__file__).resolve().parent
_UTILITY_TORCH_OPS = {
    "torch.__get__",
    "torch._set_grad_enabled",
    "torch.copy_",
    "torch.item",
    "torch.requires_grad_",
    "torch.size",
    "torch.to",
    "torch.zero_",
    "profiler._record_function_enter_new",
    "profiler._record_function_exit",
}


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_tensor_dataset(x_u8_nhwc: np.ndarray, y_i64: np.ndarray) -> TensorDataset:
    x = torch.from_numpy(x_u8_nhwc).permute(0, 3, 1, 2).to(torch.float32) / 255.0
    y = torch.from_numpy(y_i64).to(torch.long)
    norm_mean = torch.tensor([0.4914, 0.4822, 0.4465], dtype=torch.float32).view(1, 3, 1, 1)
    norm_std = torch.tensor([0.2023, 0.1994, 0.2010], dtype=torch.float32).view(1, 3, 1, 1)
    x = (x - norm_mean) / norm_std
    return TensorDataset(x, y)


def _load_cifar10_bin_dataset(bin_dir: Path, train: bool) -> TensorDataset:
    files = [bin_dir / f"data_batch_{i}.bin" for i in range(1, 6)] if train else [bin_dir / "test_batch.bin"]
    chunks = []
    for f in files:
        if not f.exists():
            raise FileNotFoundError(f"Missing CIFAR-10 binary file: {f}")
        arr = np.fromfile(str(f), dtype=np.uint8)
        if arr.size % 3073 != 0:
            raise RuntimeError(f"Invalid CIFAR-10 binary file: {f}")
        chunks.append(arr.reshape(-1, 3073))
    raw = np.concatenate(chunks, axis=0)
    labels = raw[:, 0].astype(np.int64)
    images = raw[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return _build_tensor_dataset(images, labels)


def _is_cifar10_bin_layout(path: Path) -> bool:
    required = [path / f"data_batch_{i}.bin" for i in range(1, 6)]
    required.append(path / "test_batch.bin")
    return all(p.exists() for p in required)


def _build_loaders(data_root: Path, batch_size: int, num_workers: int, use_fake_data: bool):
    tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )
    if use_fake_data:
        g = torch.Generator().manual_seed(42)
        train_x = torch.randn(5000, 3, 32, 32, generator=g)
        train_y = torch.randint(0, 10, (5000,), generator=g, dtype=torch.long)
        val_x = torch.randn(1000, 3, 32, 32, generator=g)
        val_y = torch.randint(0, 10, (1000,), generator=g, dtype=torch.long)
        train_set = TensorDataset(train_x, train_y)
        val_set = TensorDataset(val_x, val_y)
    else:
        cifar_dir = data_root / "cifar-10-batches-py"
        bin_dir_candidates = [data_root, data_root / "cifar-10-batches-bin"]
        if cifar_dir.exists():
            train_set = CIFAR10(root=str(data_root), train=True, download=False, transform=tfm)
            val_set = CIFAR10(root=str(data_root), train=False, download=False, transform=tfm)
        else:
            bin_dir = next((p for p in bin_dir_candidates if _is_cifar10_bin_layout(p)), None)
            if bin_dir is None:
                raise FileNotFoundError(f"CIFAR10 not found at {data_root}")
            train_set = _load_cifar10_bin_dataset(bin_dir, train=True)
            val_set = _load_cifar10_bin_dataset(bin_dir, train=False)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def _collect_batches(loader: DataLoader, steps: int) -> list:
    out = []
    for i, batch in enumerate(loader):
        out.append(batch)
        if steps > 0 and (i + 1) >= steps:
            break
    return out


def _evaluate(model, criterion, batches, device: str):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return total_loss / max(total, 1), total_correct / max(total, 1), total


def _normalize_op_name(op_name: Any) -> str:
    name = _name_of_func(op_name)
    if not isinstance(name, str):
        name = str(name)
    name = name.strip()
    if not name:
        return "unknown"
    if name.startswith(("aten.", "torch.", "torchvision.", "_c10d_functional.", "xla.")):
        return name
    if "." in name:
        return name
    return f"torch.{name}"


def _collect_registered_ops(env) -> set[str]:
    registered = set()
    for k in list(getattr(env, "_ops", {}).keys()) + list(getattr(env, "_decomps", {}).keys()):
        registered.add(_normalize_op_name(k))
    return registered


def run_torch4ms(args, train_batches, val_batches):
    set_ms_config(
        device_target="CPU",
        device_id=0,
        mode=ms.PYNATIVE_MODE if args.pynative else ms.GRAPH_MODE,
    )
    model_ctor = getattr(models, args.model)
    model = model_ctor(weights=None, num_classes=10).to("cpu")
    criterion = nn.CrossEntropyLoss()
    optimizer = Torch4msOptimizer(optim.SGD(model.parameters(), lr=args.lr, momentum=0.9), model)
    env = torch4ms.default_env()

    registered_ops = _collect_registered_ops(env)
    hit_counter: Counter[str] = Counter()
    unsupported_counter: Counter[str] = Counter()
    original_dispatch = env.dispatch

    def traced_dispatch(op_name, types=None, args=(), kwargs=None):
        norm_name = _normalize_op_name(op_name)
        hit_counter[norm_name] += 1
        try:
            return original_dispatch(op_name, types, args, kwargs)
        except OperatorNotFound:
            unsupported_counter[norm_name] += 1
            raise

    env.dispatch = traced_dispatch
    model.train()
    total_loss, total = 0.0, 0
    try:
        with env:
            for step, (x, y) in enumerate(train_batches, start=1):
                x, y = x.to("cpu"), y.to("cpu")
                loss = extract_and_wrap_loss_fn(model, criterion, x, y).output
                loss.backward(module=model)
                optimizer.step()
                optimizer.zero_grad()
                batch_loss = float(loss.detach().item()) if isinstance(loss, torch.Tensor) else float(loss)
                total_loss += batch_loss * x.size(0)
                total += y.size(0)
                if step % 10 == 0 or step == len(train_batches):
                    print(f"[torch4ms][train] step={step}/{len(train_batches)}, loss={batch_loss:.4f}")
    finally:
        env.dispatch = original_dispatch

    train_loss = total_loss / max(total, 1)
    _, train_acc, train_n = _evaluate(model, criterion, train_batches, "cpu")
    val_loss, val_acc, val_n = _evaluate(model, criterion, val_batches, "cpu")

    all_hit_ops = sorted(hit_counter.keys())
    missing_hit_ops = sorted([op for op in all_hit_ops if op not in registered_ops])
    missing_core_ops = sorted(
        [
            op
            for op in missing_hit_ops
            if op.startswith(("aten.", "torchvision.")) or (op.startswith("torch.") and op not in _UTILITY_TORCH_OPS)
        ]
    )
    return {
        "mode": "torch4ms",
        "model": args.model,
        "train_steps": len(train_batches),
        "train_loss": train_loss,
        "train_acc": train_acc,
        "train_samples": train_n,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "val_samples": val_n,
        "unique_hit_ops_total": len(all_hit_ops),
        "missing_hit_ops_total": len(missing_hit_ops),
        "missing_hit_ops": missing_hit_ops,
        "missing_core_ops_total": len(missing_core_ops),
        "missing_core_ops": missing_core_ops,
        "unsupported_ops_by_count": dict(unsupported_counter.most_common()),
    }


def run_torch(args, train_batches, val_batches):
    device = "cpu"
    model_ctor = getattr(models, args.model)
    model = model_ctor(weights=None, num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    model.train()
    total_loss, total = 0.0, 0
    for step, (x, y) in enumerate(train_batches, start=1):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        batch_loss = float(loss.detach().item())
        total_loss += batch_loss * x.size(0)
        total += y.size(0)
        if step % 10 == 0 or step == len(train_batches):
            print(f"[torch][train] step={step}/{len(train_batches)}, loss={batch_loss:.4f}")

    train_loss = total_loss / max(total, 1)
    train_eval_loss, train_acc, train_n = _evaluate(model, criterion, train_batches, device)
    val_loss, val_acc, val_n = _evaluate(model, criterion, val_batches, device)
    return {
        "mode": "torch",
        "model": args.model,
        "train_steps": len(train_batches),
        "train_loss": train_loss,
        "train_eval_loss": train_eval_loss,
        "train_acc": train_acc,
        "train_samples": train_n,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "val_samples": val_n,
    }


def main():
    parser = argparse.ArgumentParser(description="Standalone MobileNet torch4ms/torch experiment on CIFAR10")
    parser.add_argument("--model", type=str, default="mobilenet_v2", choices=["mobilenet_v2", "mobilenet_v3_small"])
    parser.add_argument("--mode", type=str, default="both", choices=["torch4ms", "torch", "both"])
    parser.add_argument("--data-root", type=str, default=str(Path("experiments/resnet_torchax_cifar/data")))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-steps", type=int, default=120)
    parser.add_argument("--val-steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-fake-data", action="store_true")
    parser.add_argument("--pynative", action="store_true")
    parser.add_argument("--output", type=str, default="artifacts/mobilenet_experiment_report.json")
    args = parser.parse_args()

    _set_seed(args.seed)
    if not hasattr(models, args.model):
        raise ValueError(f"Unknown model: {args.model}")

    data_root = Path(args.data_root).resolve()
    train_loader, val_loader = _build_loaders(data_root, args.batch_size, args.num_workers, args.use_fake_data)
    train_batches = _collect_batches(train_loader, args.train_steps)
    val_batches = _collect_batches(val_loader, args.val_steps)

    report = {
        "config": {
            "model": args.model,
            "mode": args.mode,
            "data_root": str(data_root),
            "batch_size": args.batch_size,
            "train_steps": len(train_batches),
            "val_steps": len(val_batches),
            "lr": args.lr,
            "use_fake_data": args.use_fake_data,
            "pynative": args.pynative,
            "seed": args.seed,
        },
        "results": {},
    }

    if args.mode in ("torch4ms", "both"):
        report["results"]["torch4ms"] = run_torch4ms(args, train_batches, val_batches)
    if args.mode in ("torch", "both"):
        report["results"]["torch"] = run_torch(args, train_batches, val_batches)

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[done] report={out_path}")
    if "torch4ms" in report["results"]:
        r = report["results"]["torch4ms"]
        print(
            f"[torch4ms][summary] model={r['model']}, train_loss={r['train_loss']:.4f}, "
            f"train_acc={r['train_acc']:.4f}, val_acc={r['val_acc']:.4f}, "
            f"missing_hit_ops_total={r['missing_hit_ops_total']}"
        )
    if "torch" in report["results"]:
        r = report["results"]["torch"]
        print(
            f"[torch][summary] model={r['model']}, train_loss={r['train_loss']:.4f}, "
            f"train_acc={r['train_acc']:.4f}, val_acc={r['val_acc']:.4f}"
        )


if __name__ == "__main__":
    main()
