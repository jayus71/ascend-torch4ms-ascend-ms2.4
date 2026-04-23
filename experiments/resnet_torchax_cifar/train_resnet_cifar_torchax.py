#!/usr/bin/env python3
import argparse
import random
from pathlib import Path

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

_EXPERIMENT_DIR = Path(__file__).resolve().parent


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _is_npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


def _resolve_runtime(device_arg: str) -> tuple[str, str]:
    if device_arg in ("npu", "ascend"):
        # torch4ms 路径下，PyTorch 张量可保留在 CPU，计算由 MindSpore Ascend 后端执行
        return "cpu", "Ascend"
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("请求使用 CUDA，但当前环境中 CUDA 不可用。")
        return "cuda", "GPU"
    if device_arg == "cpu":
        return "cpu", "CPU"

    # auto: 优先沿用当前环境中最可靠的本地设备
    if torch.cuda.is_available():
        return "cuda", "GPU"
    return "cpu", "CPU"


def _configure_ms_backend(ms_target: str, device_id: int, pynative: bool) -> str:
    ms_mode = ms.PYNATIVE_MODE if pynative else ms.GRAPH_MODE
    set_ms_config(device_target=ms_target, device_id=device_id, mode=ms_mode)
    return "PYNATIVE" if pynative else "GRAPH"


def _print_runtime_diagnostics(
    requested_device: str,
    resolved_torch_device: str,
    resolved_ms_target: str,
    ms_mode_name: str,
    data_root: Path,
    use_fake_data: bool,
) -> None:
    print(
        f"[env] torch={torch.__version__}, requested_device={requested_device}, "
        f"resolved_torch_device={resolved_torch_device}, resolved_ms_target={resolved_ms_target}, "
        f"ms_mode={ms_mode_name}"
    )
    print(
        f"[env] torch.cuda.is_available={torch.cuda.is_available()}, "
        f"torch.npu.exists={hasattr(torch, 'npu')}, torch.npu.is_available={_is_npu_available()}"
    )
    print(f"[env] data_root={data_root}, use_fake_data={use_fake_data}")

    if resolved_torch_device == "npu" and hasattr(torch, "npu"):
        try:
            current_npu_id = torch.npu.current_device()
            npu_name = torch.npu.get_device_name(current_npu_id)
            print(f"[env] npu.current_device={current_npu_id}, npu.name={npu_name}")
        except Exception as ex:  # noqa: BLE001
            print(f"[env] npu.detail_unavailable: {ex}")

    ms_target = ms.context.get_context("device_target")
    ms_mode = ms.context.get_context("mode")
    ms_device_id = ms.context.get_context("device_id")
    print(
        f"[env] mindspore.device_target={ms_target}, "
        f"mindspore.mode={ms_mode}, mindspore.device_id={ms_device_id}"
    )
    if resolved_ms_target == "Ascend" and ms_target != "Ascend":
        print(
            "[warn] 目标要求 Ascend，但 MindSpore device_target 不是 Ascend。"
            "请检查 Ascend 运行环境配置。"
        )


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
        # 预生成张量数据，避免 FakeData 在 torch4ms 环境中的索引拦截问题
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
    out = []
    for i, batch in enumerate(val_loader):
        out.append(batch)
        if val_steps > 0 and (i + 1) >= val_steps:
            break
    return out


def evaluate(model, criterion, val_batches, device):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in val_batches:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return total_loss / max(total, 1), total_correct / max(total, 1), total


def evaluate_train_subset(model, train_batches, device):
    model.eval()
    total_correct, total = 0, 0
    with torch.no_grad():
        for x, y in train_batches:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return total_correct / max(total, 1), total


def main():
    p = argparse.ArgumentParser(description="ResNet18 + CIFAR10 on torch4ms(torchax-like) path")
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
    p.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "npu", "ascend"])
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--pynative", action="store_true")
    p.add_argument("--download-cifar", action="store_true")
    p.add_argument("--use-fake-data", action="store_true")
    args = p.parse_args()

    _set_seed(42)
    torch_device, ms_target = _resolve_runtime(args.device)
    ms_mode_name = _configure_ms_backend(ms_target=ms_target, device_id=args.device_id, pynative=args.pynative)
    data_root = Path(args.data_root).resolve()
    _print_runtime_diagnostics(
        requested_device=args.device,
        resolved_torch_device=torch_device,
        resolved_ms_target=ms_target,
        ms_mode_name=ms_mode_name,
        data_root=data_root,
        use_fake_data=args.use_fake_data,
    )
    train_loader, val_loader = build_loaders(
        data_root=data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_fake_data=args.use_fake_data,
        download_cifar=args.download_cifar,
    )
    train_batches = []
    for i, batch in enumerate(train_loader):
        train_batches.append(batch)
        if i + 1 >= args.train_steps:
            break
    val_batches = _collect_val_batches(val_loader, args.val_steps)

    model = models.resnet18(num_classes=10)
    model = model.to(torch_device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Torch4msOptimizer(optim.SGD(model.parameters(), lr=args.lr, momentum=0.9), model)

    def _loss_scalar(t) -> float:
        if isinstance(t, torch.Tensor):
            return float(t.detach().item())
        return float(t)

    model.train()
    total_loss, total = 0.0, 0
    env = torch4ms.default_env()
    with env:
        for step, (x, y) in enumerate(train_batches, start=1):
            x, y = x.to(torch_device), y.to(torch_device)
            loss_wrap = extract_and_wrap_loss_fn(model, criterion, x, y)
            loss = loss_wrap.output
            batch_loss = _loss_scalar(loss)
            loss.backward(module=model)
            optimizer.step()
            optimizer.zero_grad()
            # 仅 loss 路径上的一次 train 前向会更新 BN；此处用 eval 前向算 acc，避免多算 num_batches_tracked
            total_loss += batch_loss * x.size(0)
            total += y.size(0)
            if step % 10 == 0 or step == args.train_steps:
                print(
                    f"[train] step={step}/{args.train_steps}, "
                    f"loss={batch_loss:.4f}"
                )

    train_loss = total_loss / max(total, 1)
    train_acc, train_samples = evaluate_train_subset(model, train_batches, torch_device)
    val_loss, val_acc, val_n = evaluate(model, criterion, val_batches, torch_device)

    out_dir = (_EXPERIMENT_DIR / "output").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "resnet18_cifar_torchax_smoke.pt"
    torch.save({"model": model.state_dict()}, ckpt)

    print(
        f"[summary] train_steps={args.train_steps}, train_samples={train_samples}, "
        f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}"
    )
    print(
        f"[summary] val_batches={len(val_batches)}, val_limit={args.val_steps}, "
        f"val_samples={val_n}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
    )
    print(f"[summary] checkpoint={ckpt}")
    print("[result] RESNET_CIFAR_TORCHAX_SMOKE=PASS")


if __name__ == "__main__":
    main()
