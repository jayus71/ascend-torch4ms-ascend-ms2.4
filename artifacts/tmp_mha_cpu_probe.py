import torch
import torch4ms

def run_case(name, **kwargs):
    mha = torch.nn.MultiheadAttention(embed_dim=16, num_heads=4, dropout=0.0, batch_first=False)
    q = torch.randn(5, 2, 16)
    k = torch.randn(5, 2, 16)
    v = torch.randn(5, 2, 16)
    env = torch4ms.default_env()
    try:
        with env:
            _ = mha(q, k, v, **kwargs)
        print(f"[OK] {name}")
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")

run_case('baseline_need_weights_false', need_weights=False)
run_case('with_key_padding_mask', need_weights=False, key_padding_mask=torch.zeros(2,5,dtype=torch.bool))
run_case('with_attn_mask', need_weights=False, attn_mask=torch.zeros(5,5))
