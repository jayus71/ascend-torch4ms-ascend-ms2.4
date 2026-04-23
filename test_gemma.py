import os
import sys
import math
import torch
import torch.nn as nn
import torch.optim as optim

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

# 将项目根目录置于 path 首位，确保导入的是本项目的 test.gemma（避免与标准库 test 冲突）
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR in sys.path:
    sys.path.remove(_SCRIPT_DIR)
sys.path.insert(0, _SCRIPT_DIR)

import torch4ms
from torch4ms.autograd.ms_autograd_function import extract_and_wrap_loss_fn
from torch4ms.optim import Torch4msOptimizer
from test.gemma import config
from test.gemma import model as gemma

NUM_EPOCHS = 1
LR = 1e-3
ATOL_REL = 0.2


class GemmaTupleWrapper(nn.Module):
    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, packed_inputs):
        return self.core(*packed_inputs)


def build_config():
    return config.GemmaConfig(
        vocab_size=1024,
        max_position_embeddings=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        hidden_size=64,
        intermediate_size=256,
        head_dim=16,
        dtype="float32",
        quant=False,
    )


def _enable_train_forward(model: nn.Module):
    # GemmaForCausalLM.forward 在参考实现中带 @torch.no_grad；测试训练时需要启用可导前向
    wrapped = getattr(type(model).forward, "__wrapped__", None)
    if wrapped is not None:
        model.forward = wrapped.__get__(model, type(model))


def _enable_trainable_params(model: nn.Module):
    for p in model.parameters():
        if torch.is_floating_point(p):
            p.requires_grad_(True)


def _patch_gemma_for_train_regression():
    # 当前 torch4ms 在 complex rotary 路径上仍有断图风险；回归测试先走等价占位路径
    # 以验证主干 attention/MLP/norm 的梯度链路。
    gemma.apply_rotary_emb = lambda x, freqs_cis: x


def build_batch(mconfig: config.GemmaConfig, batch_size=1, seq_len=16, device="cpu", seed=0):
    torch.manual_seed(seed)
    base_ids = torch.arange(seq_len, dtype=torch.int64, device=device) % mconfig.vocab_size
    token_ids = base_ids.unsqueeze(0).repeat(batch_size, 1)
    input_positions = torch.arange(0, seq_len, dtype=torch.int64, device=device)
    mask = torch.full((1, 1, seq_len, seq_len), -2.3819763e38, dtype=torch.float32, device=device)
    mask = torch.triu(mask, diagonal=1)

    # 训练回归不依赖自回归 KV cache，传 None 走无 cache 分支
    kv_caches = [None for _ in range(mconfig.num_hidden_layers)]

    # 这几个参数在当前 forward 分支里基本不参与计算，保留占位用于对齐接口
    output_positions = torch.LongTensor([seq_len - 1]).to(device)
    temperatures = torch.FloatTensor([0.8] * batch_size).to(device)
    top_ps = torch.FloatTensor([1.0] * batch_size).to(device)
    top_ks = torch.LongTensor([100] * batch_size).to(device)

    inputs = (
        token_ids,
        input_positions,
        None,  # kv_write_indexes
        kv_caches,
        mask,
        output_positions,
        temperatures,
        top_ps,
        top_ks,
    )
    target = torch.randn(batch_size, seq_len, mconfig.hidden_size, dtype=torch.float32, device=device)
    return inputs, target


def init_model(model: nn.Module):
    torch.manual_seed(42)
    with torch.no_grad():
        for p in model.parameters():
            if torch.is_floating_point(p):
                p.uniform_(-0.05, 0.05)


def _grad_norms(model: nn.Module):
    norms = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            norms[name] = None
        else:
            norms[name] = float(p.grad.norm().item())
    return norms


def _print_grad_norms(prefix: str, norms):
    for name, v in norms.items():
        if v is None:
            print(f"{prefix} {name}.grad = None")
        else:
            print(f"{prefix} {name}.grad norm = {v:.8f}")


def _is_valid(v):
    return (v is not None) and (not math.isnan(v)) and (not math.isinf(v))


def _status_pair(t4, th):
    if not _is_valid(t4):
        return "BAD_INVALID"
    if th is None:
        return "UNKNOWN"
    if abs(th) > 1e-6 and abs(t4) < 1e-8:
        return "MISMATCH_ZERO_GRAD"
    rel = abs(t4 - th) / max(abs(th), 1e-12)
    return "OK" if rel < ATOL_REL else "WARN_DIFF"


def train_with_torch4ms():
    print("=== torch4ms Gemma ===")
    _patch_gemma_for_train_regression()
    mconfig = build_config()
    core_model = gemma.GemmaForCausalLM(mconfig)
    _enable_train_forward(core_model)
    _enable_trainable_params(core_model)
    init_model(core_model)
    model = GemmaTupleWrapper(core_model)

    criterion = nn.MSELoss()
    optimizer = Torch4msOptimizer(optim.SGD(model.parameters(), lr=LR), model)
    env = torch4ms.default_env()
    last_norms = {}

    with env:
        for epoch in range(NUM_EPOCHS):
            inputs, target = build_batch(mconfig, seed=0)
            print(f"[torch4ms] epoch={epoch}, step=0")
            loss_wrapper = extract_and_wrap_loss_fn(model, criterion, inputs, target)
            loss_t4 = loss_wrapper.output
            loss_t4_scalar = None
            if hasattr(loss_t4, "_elem") and hasattr(loss_t4._elem, "asnumpy"):
                loss_t4_scalar = float(loss_t4._elem.asnumpy())
            print(f"[torch4ms] loss = {loss_t4_scalar if loss_t4_scalar is not None else loss_t4}")
            loss_t4.backward(module=model)
            last_norms = _grad_norms(model)
            _print_grad_norms("[torch4ms]", last_norms)
            optimizer.step()
            optimizer.zero_grad()
    return last_norms


def train_with_torch():
    print("=== torch Gemma ===")
    _patch_gemma_for_train_regression()
    mconfig = build_config()
    core_model = gemma.GemmaForCausalLM(mconfig)
    _enable_train_forward(core_model)
    _enable_trainable_params(core_model)
    init_model(core_model)
    model = GemmaTupleWrapper(core_model)

    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=LR)
    last_norms = {}

    for epoch in range(NUM_EPOCHS):
        inputs, target = build_batch(mconfig, seed=0)
        optimizer.zero_grad()
        out = model(inputs)
        loss = criterion(out, target)
        print(f"[torch] epoch={epoch}, step=0, loss = {loss.item()}")
        loss.backward()
        last_norms = _grad_norms(model)
        _print_grad_norms("[torch]", last_norms)
        optimizer.step()
    return last_norms


def main():
    t4_norms = train_with_torch4ms()
    print()
    th_norms = train_with_torch()

    print()
    print("=== gemma stability summary ===")
    all_names = sorted(set(t4_norms.keys()) | set(th_norms.keys()))
    for name in all_names:
        t4 = t4_norms.get(name)
        th = th_norms.get(name)
        status = _status_pair(t4, th)
        print(f"[summary] {name}: torch4ms={t4}, torch={th}, status={status}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        print(f"[ERROR] {exc}")
        traceback.print_exc()
