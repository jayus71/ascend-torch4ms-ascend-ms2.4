import argparse
import os

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import mindspore as ms
import torch
import torch.nn as nn
import torch.optim as optim

import torch4ms
from torch4ms.autograd.ms_autograd_function import extract_and_wrap_loss_fn
from torch4ms.ms_config import set_ms_config
from torch4ms.optim import Torch4msOptimizer


class TinyTransformerRegressor(nn.Module):
    def __init__(self, in_dim=16, d_model=32, nhead=4, ff_dim=64, num_layers=2):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=0.0,
            batch_first=True,
            activation="relu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.in_proj(x)
        x = self.encoder(x)
        x = torch.mean(x, dim=1)
        return self.head(x)


def get_dataloader():
    torch.manual_seed(0)
    x = torch.randn(4, 8, 16, dtype=torch.float32)
    y = torch.randn(4, 1, dtype=torch.float32)
    return [(x, y)]


def init_model(model: nn.Module):
    torch.manual_seed(42)
    with torch.no_grad():
        for p in model.parameters():
            p.uniform_(-0.1, 0.1)


def _print_grad_norms(prefix: str, model: nn.Module):
    for name, p in model.named_parameters():
        if p.grad is None:
            print(f"{prefix} {name}.grad = None")
        else:
            print(f"{prefix} {name}.grad norm = {float(p.grad.norm().item()):.8f}")


def run_torch4ms_only(num_epochs: int, lr: float):
    print("=== torch4ms TinyTransformer (Ascend target script) ===")
    model = TinyTransformerRegressor()
    init_model(model)
    criterion = nn.MSELoss()
    optimizer = Torch4msOptimizer(optim.SGD(model.parameters(), lr=lr), model)

    env = torch4ms.default_env()
    with env:
        for epoch in range(num_epochs):
            for step, (inputs, labels) in enumerate(get_dataloader()):
                print(f"[torch4ms] epoch={epoch}, step={step}")
                loss_wrapper = extract_and_wrap_loss_fn(model, criterion, inputs, labels)
                loss_t4 = loss_wrapper.output
                print(f"[torch4ms] loss = {loss_t4}")

                loss_t4.backward(module=model)
                _print_grad_norms("[torch4ms]", model)

                optimizer.step()
                optimizer.zero_grad()


def main():
    parser = argparse.ArgumentParser(description="Run TinyTransformer with torch4ms only")
    parser.add_argument("--device-target", default="Ascend", choices=["Ascend", "CPU", "GPU"])
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--num-epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--pynative", action="store_true")
    args = parser.parse_args()

    ms_mode = ms.PYNATIVE_MODE if args.pynative else ms.GRAPH_MODE
    set_ms_config(device_target=args.device_target, device_id=args.device_id, mode=ms_mode)
    print(
        f"[config] device_target={args.device_target}, device_id={args.device_id}, "
        f"mode={'PYNATIVE' if args.pynative else 'GRAPH'}"
    )
    run_torch4ms_only(num_epochs=args.num_epochs, lr=args.lr)


if __name__ == "__main__":
    main()
