import os
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch
import torch.nn as nn
import torch.optim as optim

import torch4ms
from torch4ms.autograd.ms_autograd_function import extract_and_wrap_loss_fn
from torch4ms.optim import Torch4msOptimizer


class TinyEmbedNorm(nn.Module):
    def __init__(self, vocab=1024, dim=64, eps=1e-6):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, token_ids):
        x = self.emb(token_ids)
        var = x.pow(2).mean(-1, keepdim=True)
        x = x / torch.sqrt(var + self.eps)
        return x * (1 + self.weight)


def init_model(m):
    torch.manual_seed(42)
    with torch.no_grad():
        for p in m.parameters():
            p.uniform_(-0.05, 0.05)


def make_inputs():
    token_ids = torch.arange(16, dtype=torch.int64).unsqueeze(0)
    target = torch.randn(1, 16, 64, dtype=torch.float32)
    return token_ids, target


def run_torch4ms():
    model = TinyEmbedNorm()
    init_model(model)
    token_ids, target = make_inputs()
    criterion = nn.MSELoss()
    opt = Torch4msOptimizer(optim.SGD(model.parameters(), lr=1e-3), model)

    env = torch4ms.default_env()
    with env:
        wrapped = extract_and_wrap_loss_fn(model, criterion, token_ids, target)
        wrapped.output.backward(module=model)
        g_emb = float(model.emb.weight.grad.norm().item())
        g_norm = float(model.weight.grad.norm().item())
        opt.zero_grad()
    return g_emb, g_norm


def run_torch():
    model = TinyEmbedNorm()
    init_model(model)
    token_ids, target = make_inputs()
    criterion = nn.MSELoss()
    opt = optim.SGD(model.parameters(), lr=1e-3)
    opt.zero_grad()
    out = model(token_ids)
    loss = criterion(out, target)
    loss.backward()
    g_emb = float(model.emb.weight.grad.norm().item())
    g_norm = float(model.weight.grad.norm().item())
    return g_emb, g_norm


if __name__ == "__main__":
    a1, b1 = run_torch4ms()
    a2, b2 = run_torch()
    print("torch4ms emb/norm grad:", a1, b1)
    print("torch emb/norm grad:", a2, b2)
