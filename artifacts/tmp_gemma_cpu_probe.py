import sys, types
# shim immutabledict
im = types.ModuleType('immutabledict')
class _IDict(dict):
    pass
im.immutabledict = lambda d: _IDict(d)
sys.modules['immutabledict'] = im
# shim sentencepiece
sp = types.ModuleType('sentencepiece')
class SentencePieceProcessor:
    def __init__(self, *args, **kwargs):
        pass
sp.SentencePieceProcessor = SentencePieceProcessor
sys.modules['sentencepiece'] = sp

import torch
import torch.nn as nn
import torch.optim as optim
import torch4ms
from torch4ms.autograd.ms_autograd_function import extract_and_wrap_loss_fn
from torch4ms.optim import Torch4msOptimizer
from test.gemma import config
from test.gemma import model as gemma

class GemmaTupleWrapper(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
    def forward(self, packed_inputs):
        return self.core(*packed_inputs)

def build_config():
    return config.GemmaConfig(vocab_size=1024,max_position_embeddings=128,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=4,hidden_size=64,intermediate_size=256,head_dim=16,dtype='float32',quant=False)

def enable_train_forward(model):
    wrapped = getattr(type(model).forward, '__wrapped__', None)
    if wrapped is not None:
        model.forward = wrapped.__get__(model, type(model))

def enable_trainable_params(model):
    for p in model.parameters():
        if torch.is_floating_point(p):
            p.requires_grad_(True)

def build_batch(mconfig, batch_size=1, seq_len=16, device='cpu', seed=0):
    torch.manual_seed(seed)
    base_ids = torch.arange(seq_len, dtype=torch.int64, device=device) % mconfig.vocab_size
    token_ids = base_ids.unsqueeze(0).repeat(batch_size, 1)
    input_positions = torch.arange(0, seq_len, dtype=torch.int64, device=device)
    mask = torch.full((1, 1, seq_len, seq_len), -2.3819763e38, dtype=torch.float32, device=device)
    mask = torch.triu(mask, diagonal=1)
    kv_caches = [None for _ in range(mconfig.num_hidden_layers)]
    output_positions = torch.LongTensor([seq_len - 1]).to(device)
    temperatures = torch.FloatTensor([0.8] * batch_size).to(device)
    top_ps = torch.FloatTensor([1.0] * batch_size).to(device)
    top_ks = torch.LongTensor([100] * batch_size).to(device)
    inputs = (token_ids, input_positions, None, kv_caches, mask, output_positions, temperatures, top_ps, top_ks)
    target = torch.randn(batch_size, seq_len, mconfig.hidden_size, dtype=torch.float32, device=device)
    return inputs, target

def run_case(name, patch_rotary):
    original = gemma.apply_rotary_emb
    if patch_rotary:
        gemma.apply_rotary_emb = lambda x, freqs_cis: x
    try:
        mconfig = build_config()
        core_model = gemma.GemmaForCausalLM(mconfig)
        enable_train_forward(core_model)
        enable_trainable_params(core_model)
        model = GemmaTupleWrapper(core_model)
        criterion = nn.MSELoss()
        optimizer = Torch4msOptimizer(optim.SGD(model.parameters(), lr=1e-3), model)
        inputs, target = build_batch(mconfig, seed=0)
        env = torch4ms.default_env()
        with env:
            loss_wrapper = extract_and_wrap_loss_fn(model, criterion, inputs, target)
            loss_t4 = loss_wrapper.output
            loss_t4.backward(module=model)
            optimizer.step(); optimizer.zero_grad()
        print(f"[OK] {name}")
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")
    finally:
        gemma.apply_rotary_emb = original

run_case('gemma_with_rotary_bypass', patch_rotary=True)
run_case('gemma_with_rotary_original', patch_rotary=False)
