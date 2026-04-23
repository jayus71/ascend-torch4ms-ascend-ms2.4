import os
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch
import torch.nn as nn
import torch.optim as optim

import torch4ms
from torch4ms.autograd.ms_autograd_function import extract_and_wrap_loss_fn
from torch4ms.optim import Torch4msOptimizer


class TinyRMSNorm(nn.Module):
    def __init__(self, dim=64, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        x = x / torch.sqrt(var + self.eps)
        return x * (1 + self.weight)


def init_model(m):
    torch.manual_seed(42)
    with torch.no_grad():
        for p in m.parameters():
            p.uniform_(-0.05, 0.05)


def run_torch4ms():
    model = TinyRMSNorm()
    init_model(model)
    x = torch.randn(1, 16, 64, dtype=torch.float32, requires_grad=True)
    y = torch.randn(1, 16, 64, dtype=torch.float32)
    criterion = nn.MSELoss()
    opt = Torch4msOptimizer(optim.SGD(model.parameters(), lr=1e-3), model)

    env = torch4ms.default_env()
    with env:
        wrapped = extract_and_wrap_loss_fn(model, criterion, x, y)
        wrapped.output.backward(module=model)
        grad = float(model.weight.grad.norm().item())
        x_grad = None if x.grad is None else float(x.grad.norm().item())
        opt.zero_grad()
    return grad, x_grad


def run_torch():
    model = TinyRMSNorm()
    init_model(model)
    x = torch.randn(1, 16, 64, dtype=torch.float32, requires_grad=True)
    y = torch.randn(1, 16, 64, dtype=torch.float32)
    criterion = nn.MSELoss()
    opt = optim.SGD(model.parameters(), lr=1e-3)
    opt.zero_grad()
    out = model(x)
    loss = criterion(out, y)
    loss.backward()
    grad = float(model.weight.grad.norm().item())
    x_grad = None if x.grad is None else float(x.grad.norm().item())
    return grad, x_grad


if __name__ == "__main__":
    g1, xg1 = run_torch4ms()
    g2, xg2 = run_torch()
    print("torch4ms weight/x grad norm:", g1, xg1)
    print("torch weight/x grad norm:", g2, xg2)
