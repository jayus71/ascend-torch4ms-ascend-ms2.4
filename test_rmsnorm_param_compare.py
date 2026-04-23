import os
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch
import torch.nn as nn
import torch.optim as optim

import torch4ms
from torch4ms.autograd.ms_autograd_function import extract_and_wrap_loss_fn
from torch4ms.optim import Torch4msOptimizer


class RMSNormParamModule(nn.Module):
    def __init__(self, dim=64, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.empty(1, 16, dim))
        self.w = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self):
        x = self.p
        var = x.pow(2).mean(-1, keepdim=True)
        x = x / torch.sqrt(var + self.eps)
        return x * (1 + self.w)


class Wrapper(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, dummy):
        return self.core()


def init_model(m):
    torch.manual_seed(42)
    with torch.no_grad():
        for p in m.parameters():
            p.uniform_(-0.05, 0.05)


def run_torch4ms():
    core = RMSNormParamModule()
    init_model(core)
    model = Wrapper(core)
    criterion = nn.MSELoss()
    target = torch.randn(1, 16, 64, dtype=torch.float32)
    dummy = torch.zeros(1)
    opt = Torch4msOptimizer(optim.SGD(model.parameters(), lr=1e-3), model)
    env = torch4ms.default_env()
    with env:
        wrapped = extract_and_wrap_loss_fn(model, criterion, dummy, target)
        wrapped.output.backward(module=model)
        gp = float(core.p.grad.norm().item())
        gw = float(core.w.grad.norm().item())
        opt.zero_grad()
    return gp, gw


def run_torch():
    core = RMSNormParamModule()
    init_model(core)
    model = Wrapper(core)
    criterion = nn.MSELoss()
    target = torch.randn(1, 16, 64, dtype=torch.float32)
    dummy = torch.zeros(1)
    out = model(dummy)
    loss = criterion(out, target)
    loss.backward()
    gp = float(core.p.grad.norm().item())
    gw = float(core.w.grad.norm().item())
    return gp, gw


if __name__ == "__main__":
    gp1, gw1 = run_torch4ms()
    gp2, gw2 = run_torch()
    print("torch4ms p/w grad:", gp1, gw1)
    print("torch p/w grad:", gp2, gw2)
