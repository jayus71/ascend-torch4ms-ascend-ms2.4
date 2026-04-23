import argparse
import math
import os
import random
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import mindspore as ms
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torchvision.datasets import CIFAR10

import torch4ms
from torch4ms.autograd.ms_autograd_function import extract_and_wrap_loss_fn
from torch4ms.ms_config import set_ms_config
from torch4ms.optim import Torch4msOptimizer

if hasattr(torch.backends, "mkldnn"):
    torch.backends.mkldnn.enabled = False


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _build_tensor_batch(x_u8_nhwc: np.ndarray, y_i64: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(x_u8_nhwc).permute(0, 3, 1, 2).to(torch.float32) / 255.0
    y = torch.from_numpy(y_i64).to(torch.long)
    norm_mean = torch.tensor([0.4914, 0.4822, 0.4465], dtype=torch.float32).view(1, 3, 1, 1)
    norm_std = torch.tensor([0.2023, 0.1994, 0.2010], dtype=torch.float32).view(1, 3, 1, 1)
    x = (x - norm_mean) / norm_std
    return x, y


def _is_bin_layout(path: Path) -> bool:
    required = [path / f"data_batch_{i}.bin" for i in range(1, 6)]
    required.append(path / "test_batch.bin")
    return all(p.exists() for p in required)


def _load_first_batch_from_bin(bin_dir: Path, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    f = bin_dir / "data_batch_1.bin"
    arr = np.fromfile(str(f), dtype=np.uint8)
    if arr.size % 3073 != 0:
        raise RuntimeError(f"CIFAR-10 binary 文件尺寸异常: {f}")
    raw = arr.reshape(-1, 3073)[:batch_size]
    labels = raw[:, 0].astype(np.int64)
    images = raw[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return _build_tensor_batch(images, labels)


def _load_first_batch(args) -> tuple[torch.Tensor, torch.Tensor]:
    if args.use_fake_data:
        g = torch.Generator().manual_seed(42)
        x = torch.randn(args.batch_size, 3, 32, 32, generator=g)
        y = torch.randint(0, 10, (args.batch_size,), generator=g, dtype=torch.long)
        norm_mean = torch.tensor([0.4914, 0.4822, 0.4465], dtype=torch.float32).view(1, 3, 1, 1)
        norm_std = torch.tensor([0.2023, 0.1994, 0.2010], dtype=torch.float32).view(1, 3, 1, 1)
        return (x - norm_mean) / norm_std, y

    data_root = Path(args.data_root).resolve()
    cifar_dir = data_root / "cifar-10-batches-py"
    if cifar_dir.exists():
        tfm = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ]
        )
        ds = CIFAR10(root=str(data_root), train=True, download=False, transform=tfm)
        xs = []
        ys = []
        for i in range(args.batch_size):
            x, y = ds[i]
            xs.append(x)
            ys.append(y)
        return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)

    candidates = [
        data_root,
        data_root / "cifar-10-batches-bin",
        data_root / ".cifar-10-python.tar.gz.parts" / "cifar-10-batches-bin",
    ]
    bin_dir = next((p for p in candidates if _is_bin_layout(p)), None)
    if bin_dir is None:
        raise FileNotFoundError(
            f"未找到可用 CIFAR10 数据目录: {data_root}。"
            "可加 --use-fake-data 做链路对比。"
        )
    return _load_first_batch_from_bin(bin_dir, args.batch_size)


def _grad_norms(model: nn.Module) -> dict[str, float | None]:
    out = {}
    for name, p in model.named_parameters():
        out[name] = None if p.grad is None else float(p.grad.norm().item())
    return out


def _param_update_norms(before: dict[str, torch.Tensor], after_model: nn.Module) -> dict[str, float]:
    out = {}
    for name, p in after_model.named_parameters():
        out[name] = float((p.detach() - before[name]).norm().item())
    return out


def _is_valid(v: float | None) -> bool:
    return (v is not None) and (not math.isnan(v)) and (not math.isinf(v))


def _status_pair(a: float | None, b: float | None, rel_tol: float) -> str:
    if not _is_valid(a):
        return "BAD_INVALID"
    if b is None:
        return "UNKNOWN"
    if abs(b) > 1e-6 and abs(a) < 1e-8:
        return "MISMATCH_ZERO"
    rel = abs(a - b) / max(abs(b), 1e-12)
    return "OK" if rel < rel_tol else "WARN_DIFF"


def _run_torch_step(model: nn.Module, x: torch.Tensor, y: torch.Tensor, lr: float) -> tuple[float, dict, dict]:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()
    grad_norm = _grad_norms(model)
    optimizer.step()
    upd_norm = _param_update_norms(before, model)
    return float(loss.item()), grad_norm, upd_norm


def _run_torch4ms_step(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    lr: float,
    device_target: str,
    device_id: int,
    pynative: bool,
) -> tuple[str, dict, dict]:
    ms_mode = ms.PYNATIVE_MODE if pynative else ms.GRAPH_MODE
    set_ms_config(device_target=device_target, device_id=device_id, mode=ms_mode)
    criterion = nn.CrossEntropyLoss()
    optimizer = Torch4msOptimizer(optim.SGD(model.parameters(), lr=lr, momentum=0.9), model)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    env = torch4ms.default_env()
    with env:
        loss_wrap = extract_and_wrap_loss_fn(model, criterion, x, y)
        loss = loss_wrap.output
        loss.backward(module=model)
        grad_norm = _grad_norms(model)
        optimizer.step()
    upd_norm = _param_update_norms(before, model)
    return str(loss), grad_norm, upd_norm


def main():
    p = argparse.ArgumentParser(description="ResNet single-step torch4ms vs torch comparator")
    p.add_argument("--data-root", default="./experiments/resnet_torchax_cifar/data")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--device-target", default="Ascend", choices=["Ascend", "CPU", "GPU"])
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--pynative", action="store_true")
    p.add_argument("--use-fake-data", action="store_true")
    p.add_argument("--rel-tol", type=float, default=0.2)
    args = p.parse_args()

    set_seed(42)
    x_cpu, y_cpu = _load_first_batch(args)

    base = models.resnet18(num_classes=10)
    state = {k: v.detach().clone() for k, v in base.state_dict().items()}

    model_torch = models.resnet18(num_classes=10)
    model_torch.load_state_dict(state)
    torch_loss, torch_grad, torch_upd = _run_torch_step(model_torch, x_cpu, y_cpu, args.lr)

    model_t4 = models.resnet18(num_classes=10)
    model_t4.load_state_dict(state)
    t4_loss, t4_grad, t4_upd = _run_torch4ms_step(
        model_t4,
        x_cpu,
        y_cpu,
        args.lr,
        args.device_target,
        args.device_id,
        args.pynative,
    )

    print("=== ResNet one-step compare ===")
    print(f"[loss] torch={torch_loss:.8f}")
    print(f"[loss] torch4ms={t4_loss}")
    print()
    print("=== grad norm compare ===")
    for name in sorted(set(torch_grad.keys()) | set(t4_grad.keys())):
        a = t4_grad.get(name)
        b = torch_grad.get(name)
        st = _status_pair(a, b, args.rel_tol)
        print(f"[grad] {name}: torch4ms={a}, torch={b}, status={st}")
    print()
    print("=== update norm compare ===")
    for name in sorted(set(torch_upd.keys()) | set(t4_upd.keys())):
        a = t4_upd.get(name)
        b = torch_upd.get(name)
        st = _status_pair(a, b, args.rel_tol)
        print(f"[update] {name}: torch4ms={a}, torch={b}, status={st}")
    print()
    print(
        f"[context] mindspore.device_target={ms.context.get_context('device_target')}, "
        f"device_id={ms.context.get_context('device_id')}, mode={ms.context.get_context('mode')}"
    )


if __name__ == "__main__":
    main()
