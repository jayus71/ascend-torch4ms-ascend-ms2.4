import os
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch
import torch.nn as nn
import torch.optim as optim

import torch4ms
from torch4ms.autograd.ms_autograd_function import extract_and_wrap_loss_fn
from torch4ms.optim import Torch4msOptimizer


class ChainModule(nn.Module):
    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode
        self.p = nn.Parameter(torch.empty(1, 16, 64))
        self.w = nn.Parameter(torch.zeros(64))

    def forward(self, _dummy):
        x = self.p
        if self.mode == "identity":
            out = x
        elif self.mode == "pow":
            out = x.pow(2)
        elif self.mode == "pow_mean":
            out = x.pow(2).mean(-1, keepdim=True)
        elif self.mode == "norm_core":
            var = x.pow(2).mean(-1, keepdim=True)
            out = x / torch.sqrt(var + 1e-6)
        elif self.mode == "norm_full":
            var = x.pow(2).mean(-1, keepdim=True)
            out = (x / torch.sqrt(var + 1e-6)) * (1 + self.w)
        else:
            raise ValueError(self.mode)
        return out


def init_model(m):
    torch.manual_seed(42)
    with torch.no_grad():
        for p in m.parameters():
            p.uniform_(-0.05, 0.05)


def run_once(mode: str, use_t4: bool):
    model = ChainModule(mode)
    init_model(model)
    dummy = torch.zeros(1)
    out_ref = model(dummy).detach()
    target = torch.randn_like(out_ref)
    criterion = nn.MSELoss()

    if use_t4:
        opt = Torch4msOptimizer(optim.SGD(model.parameters(), lr=1e-3), model)
        env = torch4ms.default_env()
        with env:
            wrapped = extract_and_wrap_loss_fn(model, criterion, dummy, target)
            wrapped.output.backward(module=model)
            gp = float(model.p.grad.norm().item())
            gw = None if model.w.grad is None else float(model.w.grad.norm().item())
            opt.zero_grad()
        return gp, gw

    opt = optim.SGD(model.parameters(), lr=1e-3)
    opt.zero_grad()
    out = model(dummy)
    loss = criterion(out, target)
    loss.backward()
    gp = float(model.p.grad.norm().item())
    gw = None if model.w.grad is None else float(model.w.grad.norm().item())
    return gp, gw


if __name__ == "__main__":
    modes = ["identity", "pow", "pow_mean", "norm_core", "norm_full"]
    for mode in modes:
        gp_t4, gw_t4 = run_once(mode, True)
        gp_th, gw_th = run_once(mode, False)
        ratio = gp_t4 / gp_th if gp_th != 0 else float("nan")
        print(f"{mode}: p_grad torch4ms={gp_t4:.8f}, torch={gp_th:.8f}, ratio={ratio:.6f}, w_grad_t4={gw_t4}, w_grad_torch={gw_th}")
