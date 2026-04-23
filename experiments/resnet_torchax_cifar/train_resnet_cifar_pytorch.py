#!/usr/bin/env python3
"""ResNet18 + CIFAR10：纯 PyTorch 训练（无 MindSpore / torch4ms）。

与 train_resnet_cifar_torchax.py 使用相同默认数据根、归一化、batch、学习率；默认 train 50 步、验证完整集（--val-steps>0 可截断）；
训练循环与 torch4ms 版对齐（每步仅一次 train 前向更新 BN，train acc 用 eval 前向统计）。
checkpoint 默认可与 compare_checkpoints.py 对比；一键双跑见 run_torch_vs_torch4ms_smoke.py。
"""
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms
from torchvision.datasets import CIFAR10

_EXPERIMENT_DIR = Path(__file__).resolve().parent


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "npu") and torch.npu.is_available():
        try:
            torch.npu.manual_seed_all(seed)
        except Exception:  # noqa: BLE001
            pass


def _is_npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


def _resolve_torch_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("请求使用 CUDA，但当前环境中 CUDA 不可用。")
        return torch.device("cuda")
    if device_arg == "npu":
        if not _is_npu_available():
            raise RuntimeError("请求使用 NPU，但当前环境中 torch.npu 不可用。")
        return torch.device("npu")

    if _is_npu_available():
        return torch.device("npu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _print_runtime(device_requested: str, device: torch.device, data_root: Path, use_fake_data: bool) -> None:
    print(
        f"[env] torch={torch.__version__}, requested_device={device_requested}, "
        f"torch_device={device}"
    )
    print(
        f"[env] cuda={torch.cuda.is_available()}, "
        f"npu_available={_is_npu_available()}"
    )
    print(f"[env] data_root={data_root}, use_fake_data={use_fake_data}")


def _build_tensor_dataset(x_u8_nhwc: np.ndarray, y_i64: np.ndarray) -> TensorDataset:
    x = torch.from_numpy(x_u8_nhwc).permute(0, 3, 1, 2).to(torch.float32) / 255.0
    y = torch.from_numpy(y_i64).to(torch.long)
    norm_mean = torch.tensor([0.4914, 0.4822, 0.4465], dtype=torch.float32).view(1, 3, 1, 1)
    norm_std = torch.tensor([0.2023, 0.1994, 0.2010], dtype=torch.float32).view(1, 3, 1, 1)
    x = (x - norm_mean) / norm_std
    return TensorDataset(x, y)


def _load_cifar10_bin_dataset(bin_dir: Path, train: bool) -> TensorDataset:
    if train:
        files = [bin_dir / f"data_batch_{i}.bin" for i in range(1, 6)]
    else:
        files = [bin_dir / "test_batch.bin"]

    chunks = []
    for f in files:
        if not f.exists():
            raise FileNotFoundError(f"未找到 CIFAR-10 binary 文件: {f}")
        arr = np.fromfile(str(f), dtype=np.uint8)
        if arr.size % 3073 != 0:
            raise RuntimeError(f"CIFAR-10 binary 文件尺寸异常: {f}")
        chunks.append(arr.reshape(-1, 3073))

    raw = np.concatenate(chunks, axis=0)
    labels = raw[:, 0].astype(np.int64)
    images = raw[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return _build_tensor_dataset(images, labels)


def _is_cifar10_bin_layout(path: Path) -> bool:
    required = [path / f"data_batch_{i}.bin" for i in range(1, 6)]
    required.append(path / "test_batch.bin")
    return all(p.exists() for p in required)


def build_loaders(
    data_root: Path,
    batch_size: int,
    num_workers: int,
    use_fake_data: bool,
    download_cifar: bool,
):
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

        norm_mean = torch.tensor([0.4914, 0.4822, 0.4465], dtype=torch.float32).view(1, 3, 1, 1)
        norm_std = torch.tensor([0.2023, 0.1994, 0.2010], dtype=torch.float32).view(1, 3, 1, 1)
        train_x = (train_x - norm_mean) / norm_std
        val_x = (val_x - norm_mean) / norm_std
        train_set = TensorDataset(train_x, train_y)
        val_set = TensorDataset(val_x, val_y)
    else:
        cifar_dir = data_root / "cifar-10-batches-py"
        bin_dir_candidates = [
            data_root,
            data_root / "cifar-10-batches-bin",
            data_root / ".cifar-10-python.tar.gz.parts" / "cifar-10-batches-bin",
        ]

        if cifar_dir.exists():
            train_set = CIFAR10(root=str(data_root), train=True, download=False, transform=tfm)
            val_set = CIFAR10(root=str(data_root), train=False, download=False, transform=tfm)
        else:
            bin_dir = next((p for p in bin_dir_candidates if _is_cifar10_bin_layout(p)), None)
            if bin_dir is not None:
                train_set = _load_cifar10_bin_dataset(bin_dir, train=True)
                val_set = _load_cifar10_bin_dataset(bin_dir, train=False)
            elif download_cifar:
                print(f"[data] 本地未找到 CIFAR10，尝试自动下载到: {data_root}")
                train_set = CIFAR10(root=str(data_root), train=True, download=True, transform=tfm)
                val_set = CIFAR10(root=str(data_root), train=False, download=True, transform=tfm)
                print("[data] CIFAR10 自动下载完成")
            else:
                existing = sorted(p.name for p in data_root.iterdir()) if data_root.exists() else []
                raise FileNotFoundError(
                    f"未找到 CIFAR10 数据: {data_root}。"
                    f" 已有条目: {existing}。"
                    " 请放置 cifar-10-batches-py 或 .bin 批次文件，或使用 --download-cifar / --use-fake-data。"
                )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def _collect_val_batches(val_loader: DataLoader, val_steps: int) -> list:
    """val_steps <= 0 表示跑完整验证集。"""
    out: list = []
    for i, batch in enumerate(val_loader):
        out.append(batch)
        if val_steps > 0 and (i + 1) >= val_steps:
            break
    return out


def evaluate(model: nn.Module, criterion: nn.Module, val_batches: list, device: torch.device):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in val_batches:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total += x.size(0)
    return total_loss / max(total, 1), total_correct / max(total, 1), total


def main() -> None:
    p = argparse.ArgumentParser(description="ResNet18 + CIFAR10 纯 PyTorch smoke 训练")
    p.add_argument("--data-root", default=str(_EXPERIMENT_DIR / "data"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--train-steps", type=int, default=50)
    p.add_argument(
        "--val-steps",
        type=int,
        default=0,
        help="验证集 batch 数上限；<=0 表示完整验证集（CIFAR10 测试集约 10000 张）",
    )
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "npu"])
    p.add_argument("--download-cifar", action="store_true")
    p.add_argument("--use-fake-data", action="store_true")
    args = p.parse_args()

    _set_seed(42)
    device = _resolve_torch_device(args.device)
    data_root = Path(args.data_root).resolve()
    _print_runtime(args.device, device, data_root, args.use_fake_data)

    train_loader, val_loader = build_loaders(
        data_root=data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_fake_data=args.use_fake_data,
        download_cifar=args.download_cifar,
    )
    train_batches: list = []
    for i, batch in enumerate(train_loader):
        train_batches.append(batch)
        if i + 1 >= args.train_steps:
            break
    val_batches = _collect_val_batches(val_loader, args.val_steps)

    model = models.resnet18(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for step, (x, y) in enumerate(train_batches, start=1):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        batch_loss = loss.detach().item()
        loss.backward()
        optimizer.step()
        # 与 torch4ms 脚本一致：仅一次 train 前向更新 BN；准确率用 eval 前向（不递增 num_batches_tracked）
        with torch.no_grad():
            model.eval()
            logits_eval = model(x)
            batch_correct = (logits_eval.argmax(dim=1) == y).sum().item()
            model.train()

        total_loss += batch_loss * x.size(0)
        total_correct += batch_correct
        total += x.size(0)
        if step % 10 == 0 or step == args.train_steps:
            print(
                f"[train] step={step}/{args.train_steps}, "
                f"loss={batch_loss:.4f}, acc={batch_correct / x.size(0):.4f}"
            )

    train_loss = total_loss / max(total, 1)
    train_acc = total_correct / max(total, 1)
    val_loss, val_acc, val_n = evaluate(model, criterion, val_batches, device)

    out_dir = (_EXPERIMENT_DIR / "output").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "resnet18_cifar_pytorch_smoke.pt"
    torch.save({"model": model.state_dict()}, ckpt)

    print(f"[summary] train_steps={args.train_steps}, train_loss={train_loss:.4f}, train_acc={train_acc:.4f}")
    print(
        f"[summary] val_batches={len(val_batches)}, val_limit={args.val_steps}, "
        f"val_samples={val_n}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
    )
    print(f"[summary] checkpoint={ckpt}")
    print("[result] RESNET_CIFAR_PYTORCH_SMOKE=PASS")


if __name__ == "__main__":
    main()
