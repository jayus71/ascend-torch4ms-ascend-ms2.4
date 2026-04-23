import argparse
import json
import os
import random
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
import torch
import torchvision.models as tv_models

import torch4ms
from torch4ms.tensor import OperatorNotFound, _name_of_func


if hasattr(torch.backends, "mkldnn"):
    torch.backends.mkldnn.enabled = False


@dataclass(frozen=True)
class ModelSpec:
    name: str
    input_size: int = 224


COMMON_BACKBONES: list[ModelSpec] = [
    ModelSpec("resnet18", 224),
    ModelSpec("resnet50", 224),
    ModelSpec("mobilenet_v2", 224),
    ModelSpec("mobilenet_v3_small", 224),
    ModelSpec("efficientnet_b0", 224),
    ModelSpec("densenet121", 224),
    ModelSpec("vgg16", 224),
    ModelSpec("convnext_tiny", 224),
    ModelSpec("regnet_y_400mf", 224),
    ModelSpec("shufflenet_v2_x1_0", 224),
    ModelSpec("squeezenet1_1", 224),
    ModelSpec("mnasnet1_0", 224),
    ModelSpec("swin_t", 224),
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_op_name(op_name: Any) -> str:
    name = _name_of_func(op_name)
    if not isinstance(name, str):
        name = str(name)
    name = name.strip()
    if not name:
        return "unknown"
    if name.startswith(("aten.", "torch.", "torchvision.", "_c10d_functional.", "xla.")):
        return name
    if "." in name:
        return name
    return f"torch.{name}"


def reduce_to_scalar_loss(output: Any):
    if isinstance(output, torch.Tensor):
        return output.float().mean()
    if hasattr(output, "logits"):
        return reduce_to_scalar_loss(output.logits)
    if isinstance(output, dict):
        losses = [reduce_to_scalar_loss(v) for v in output.values()]
        return sum(losses)
    if isinstance(output, (list, tuple)):
        losses = [reduce_to_scalar_loss(v) for v in output]
        return sum(losses)
    raise TypeError(f"Unsupported model output type for loss reduction: {type(output)}")


def get_available_model_specs(requested: Optional[list[str]]) -> list[ModelSpec]:
    available = []
    if requested:
        wanted = {x.strip() for x in requested if x.strip()}
        for name in sorted(wanted):
            if not hasattr(tv_models, name):
                print(f"[warn] torchvision.models 不存在: {name}，已跳过")
                continue
            in_size = 299 if name == "inception_v3" else 224
            available.append(ModelSpec(name=name, input_size=in_size))
        return available

    for spec in COMMON_BACKBONES:
        if hasattr(tv_models, spec.name):
            available.append(spec)
    return available


def collect_registered_ops(env) -> set[str]:
    registered = set()
    for k in list(getattr(env, "_ops", {}).keys()) + list(getattr(env, "_decomps", {}).keys()):
        registered.add(normalize_op_name(k))
    return registered


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run torchvision backbones in torch4ms env and collect hit aten/torch ops."
    )
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Comma-separated torchvision model names. Empty means a built-in common backbone list.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="artifacts/torchvision_backbone_op_coverage.json")
    args = parser.parse_args()

    set_seed(args.seed)
    requested = [x for x in args.models.split(",")] if args.models else None
    model_specs = get_available_model_specs(requested)
    if not model_specs:
        raise RuntimeError("没有可运行的 torchvision 模型，请检查 torchvision 安装和 --models 参数。")

    print(f"[info] 准备运行模型数: {len(model_specs)}")
    print(f"[info] 模型列表: {', '.join(x.name for x in model_specs)}")

    env = torch4ms.default_env()
    registered_ops = collect_registered_ops(env)

    global_counter: Counter[str] = Counter()
    per_model_counter: dict[str, Counter[str]] = defaultdict(Counter)
    unsupported_counter: Counter[str] = Counter()
    model_results: list[dict[str, Any]] = []

    current_model_name = "unknown"
    last_op_name = "unknown"

    original_dispatch = env.dispatch

    def traced_dispatch(op_name, types=None, args=(), kwargs=None):
        nonlocal last_op_name
        norm_name = normalize_op_name(op_name)
        last_op_name = norm_name
        global_counter[norm_name] += 1
        per_model_counter[current_model_name][norm_name] += 1
        try:
            return original_dispatch(op_name, types, args, kwargs)
        except OperatorNotFound:
            unsupported_counter[norm_name] += 1
            raise

    env.dispatch = traced_dispatch

    for spec in model_specs:
        current_model_name = spec.name
        last_op_name = "unknown"
        print(f"\n=== [{spec.name}] forward + backward ===")
        try:
            model_ctor = getattr(tv_models, spec.name)
            model = model_ctor(weights=None)
            model.train()

            x = torch.randn(args.batch_size, 3, spec.input_size, spec.input_size, dtype=torch.float32)
            with env:
                out = model(x)
                loss = reduce_to_scalar_loss(out)
                loss.backward(module=model)

            hit_ops = sorted(per_model_counter[spec.name].keys())
            missing_hit_ops = [op for op in hit_ops if op not in registered_ops]
            model_results.append(
                {
                    "model": spec.name,
                    "status": "ok",
                    "hit_ops": len(hit_ops),
                    "total_dispatch_calls": int(sum(per_model_counter[spec.name].values())),
                    "missing_hit_ops": len(missing_hit_ops),
                    "first_10_missing_hit_ops": missing_hit_ops[:10],
                }
            )
            print(
                f"[ok] {spec.name}: unique_ops={len(hit_ops)}, "
                f"dispatch_calls={sum(per_model_counter[spec.name].values())}"
            )
        except Exception as exc:
            hit_ops = sorted(per_model_counter[spec.name].keys())
            missing_hit_ops = [op for op in hit_ops if op not in registered_ops]
            model_results.append(
                {
                    "model": spec.name,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "last_op": last_op_name,
                    "hit_ops_before_fail": len(hit_ops),
                    "missing_hit_ops_before_fail": len(missing_hit_ops),
                    "first_10_missing_hit_ops_before_fail": missing_hit_ops[:10],
                    "traceback_tail": traceback.format_exc().splitlines()[-8:],
                }
            )
            print(f"[failed] {spec.name}: {type(exc).__name__}: {exc}")
            print(f"[failed] last_op={last_op_name}, hit_ops_before_fail={len(hit_ops)}")

    all_hit_ops = sorted(global_counter.keys())
    all_missing_hit_ops = sorted([op for op in all_hit_ops if op not in registered_ops])

    summary = {
        "timestamp": datetime.now().isoformat(),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "models_total": len(model_specs),
        "models_ok": sum(1 for x in model_results if x["status"] == "ok"),
        "models_failed": sum(1 for x in model_results if x["status"] != "ok"),
        "unique_hit_ops_total": len(all_hit_ops),
        "unique_hit_aten_ops": len([x for x in all_hit_ops if x.startswith("aten.")]),
        "unique_hit_torch_ops": len([x for x in all_hit_ops if x.startswith("torch.")]),
        "registered_ops_total": len(registered_ops),
        "missing_hit_ops_total": len(all_missing_hit_ops),
    }

    report = {
        "summary": summary,
        "top_100_hit_ops_by_count": dict(global_counter.most_common(100)),
        "all_hit_ops": all_hit_ops,
        "all_missing_hit_ops": all_missing_hit_ops,
        "unsupported_ops_by_count": dict(unsupported_counter.most_common()),
        "per_model_results": model_results,
    }

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== Coverage Summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"[done] 报告已写入: {args.output}")


if __name__ == "__main__":
    main()
