#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试新添加的算子实现
参考 torchax 的算子实现，使用 MindSpore 后端
"""

import sys
import traceback
import torch
import torch4ms

def test_operator(name, func, *args, **kwargs):
    """测试单个算子"""
    try:
        result = func(*args, **kwargs)
        print(f"OK {name}: 成功")
        if hasattr(result, 'shape'):
            print(f"  形状: {result.shape}, 类型: {type(result)}")
        elif isinstance(result, tuple):
            print(f"  返回元组，长度: {len(result)}")
            for i, r in enumerate(result):
                if hasattr(r, 'shape'):
                    print(f"    [{i}] 形状: {r.shape}, 类型: {type(r)}")
        return name, True, result
    except Exception as e:
        print(f"X {name}: 失败 - {str(e)}")
        traceback.print_exc()
        return name, False, None


def main():
    """主测试函数"""
    print("=" * 60)
    print("测试新添加的算子实现")
    print("=" * 60)
    
    env = torch4ms.default_env()
    with env:
        # 创建测试张量 - 在环境中使用 torch 创建会自动转换为 torch4ms.Tensor
        print("\n创建测试张量...")
        x = torch.randn(3, 4)
        y = torch.randn(3, 4)
        z = torch.randn(4, 5)
        x_int = torch.randint(0, 10, (3, 4))
        
        print(f"x.shape: {x.shape}")
        print(f"y.shape: {y.shape}")
        print(f"z.shape: {z.shape}")
        
        results = []
        
        # 1. 基础运算算子
        print("\n" + "=" * 60)
        print("1. 基础运算算子")
        print("=" * 60)
        
        results.append(test_operator("clone", lambda: x.clone()))
        results.append(test_operator("trunc", lambda: torch.ops.aten.trunc(x)))
        results.append(test_operator("floor", lambda: torch.ops.aten.floor(x)))
        results.append(test_operator("ceil", lambda: torch.ops.aten.ceil(x)))
        results.append(test_operator("round", lambda: torch.ops.aten.round(x)))
        results.append(test_operator("sign", lambda: torch.ops.aten.sign(x)))
        results.append(test_operator("reciprocal", lambda: torch.ops.aten.reciprocal(x + 1.0)))  # 避免除零
        
        # 2. 数学函数算子
        print("\n" + "=" * 60)
        print("2. 数学函数算子")
        print("=" * 60)
        
        results.append(test_operator("log1p", lambda: torch.ops.aten.log1p(x.abs())))  # abs 避免负数
        results.append(test_operator("expm1", lambda: torch.ops.aten.expm1(x)))
        results.append(test_operator("logaddexp", lambda: torch.ops.aten.logaddexp(x, y)))
        results.append(test_operator("hypot", lambda: torch.ops.aten.hypot(x, y)))
        
        # 3. 统计算子
        print("\n" + "=" * 60)
        print("3. 统计算子")
        print("=" * 60)
        
        results.append(test_operator("prod (dim=None)", lambda: torch.ops.aten.prod(x)))
        results.append(test_operator("prod (dim=0)", lambda: torch.ops.aten.prod(x, dim=0)))
        results.append(test_operator("var (dim=None)", lambda: torch.ops.aten.var(x)))
        results.append(test_operator("var (dim=0)", lambda: torch.ops.aten.var(x, dim=0)))
        results.append(test_operator("std (dim=None)", lambda: torch.ops.aten.std(x)))
        results.append(test_operator("std (dim=0)", lambda: torch.ops.aten.std(x, dim=0)))
        results.append(test_operator("amax", lambda: torch.ops.aten.amax(x, dim=0)))
        results.append(test_operator("amin", lambda: torch.ops.aten.amin(x, dim=0)))
        results.append(test_operator("maximum", lambda: torch.ops.aten.maximum(x, y)))
        results.append(test_operator("minimum", lambda: torch.ops.aten.minimum(x, y)))
        
        # 4. 逻辑算子
        print("\n" + "=" * 60)
        print("4. 逻辑算子")
        print("=" * 60)
        
        mask = torch.randn(3, 4) > 0
        results.append(test_operator("all (dim=None)", lambda: torch.ops.aten.all(mask)))
        results.append(test_operator("all (dim=0)", lambda: torch.ops.aten.all(mask, dim=0)))
        results.append(test_operator("any (dim=None)", lambda: torch.ops.aten.any(mask)))
        results.append(test_operator("any (dim=0)", lambda: torch.ops.aten.any(mask, dim=0)))
        results.append(test_operator("logical_and", lambda: torch.ops.aten.logical_and(mask, mask)))
        results.append(test_operator("logical_or", lambda: torch.ops.aten.logical_or(mask, ~mask)))
        results.append(test_operator("logical_not", lambda: torch.ops.aten.logical_not(mask)))
        results.append(test_operator("logical_xor", lambda: torch.ops.aten.logical_xor(mask, ~mask)))
        results.append(test_operator("isnan", lambda: torch.ops.aten.isnan(x)))
        results.append(test_operator("isfinite", lambda: torch.ops.aten.isfinite(x)))
        results.append(test_operator("isinf", lambda: torch.ops.aten.isinf(x)))
        
        # 5. 矩阵操作算子
        print("\n" + "=" * 60)
        print("5. 矩阵操作算子")
        print("=" * 60)
        
        matrix = torch.randn(4, 4)
        results.append(test_operator("diag (extract)", lambda: torch.ops.aten.diag(matrix)))
        results.append(test_operator("diag (construct)", lambda: torch.ops.aten.diagflat(torch.arange(4))))
        results.append(test_operator("triu", lambda: torch.ops.aten.triu(matrix)))
        results.append(test_operator("tril", lambda: torch.ops.aten.tril(matrix)))
        results.append(test_operator("triu (diagonal=1)", lambda: torch.ops.aten.triu(matrix, diagonal=1)))
        results.append(test_operator("tril (diagonal=-1)", lambda: torch.ops.aten.tril(matrix, diagonal=-1)))
        results.append(test_operator("diagonal", lambda: torch.ops.aten.diagonal(matrix)))
        results.append(test_operator("triu_indices", lambda: torch.ops.aten.triu_indices(4, 4)))
        results.append(test_operator("tril_indices", lambda: torch.ops.aten.tril_indices(4, 4)))
        
        # 6. 索引和选择算子
        print("\n" + "=" * 60)
        print("6. 索引和选择算子")
        print("=" * 60)
        
        indices = torch.tensor([0, 2])
        results.append(test_operator("take", lambda: torch.ops.aten.take(x, torch.tensor([0, 5, 10]))))
        results.append(test_operator("index_select", lambda: torch.ops.aten.index_select(x, dim=0, index=indices)))
        results.append(test_operator("gather", lambda: torch.ops.aten.gather(x, dim=1, index=torch.randint(0, 4, (3, 2)))))
        results.append(test_operator("narrow", lambda: torch.ops.aten.narrow(x, dim=1, start=1, length=2)))
        results.append(test_operator("slice", lambda: torch.ops.aten.slice(x, dim=1, start=1, end=3)))
        results.append(test_operator("select", lambda: torch.ops.aten.select(x, dim=1, index=1)))
        
        # 7. 张量变形算子
        print("\n" + "=" * 60)
        print("7. 张量变形算子")
        print("=" * 60)
        
        results.append(test_operator("repeat", lambda: torch.ops.aten.repeat(x, (2, 3))))
        results.append(test_operator("flip", lambda: torch.ops.aten.flip(x, dims=(0,))))
        results.append(test_operator("flip (all dims)", lambda: torch.ops.aten.flip(x, dims=(0, 1))))
        results.append(test_operator("roll", lambda: torch.ops.aten.roll(x, shifts=1, dims=1)))
        results.append(test_operator("broadcast_to", lambda: torch.ops.aten.broadcast_to(torch.randn(4), (3, 4))))
        results.append(test_operator("contiguous", lambda: torch.ops.aten.contiguous(x)))
        
        # 8. 排序和TopK算子
        print("\n" + "=" * 60)
        print("8. 排序和TopK算子")
        print("=" * 60)
        
        results.append(test_operator("topk (k=2)", lambda: torch.ops.aten.topk(x, k=2, dim=1)))
        results.append(test_operator("topk (k=2, largest=False)", lambda: torch.ops.aten.topk(x, k=2, dim=1, largest=False)))
        results.append(test_operator("sort (dim=1)", lambda: torch.ops.aten.sort(x, dim=1)))
        results.append(test_operator("sort (dim=1, descending=True)", lambda: torch.ops.aten.sort(x, dim=1, descending=True)))
        results.append(test_operator("argsort (dim=1)", lambda: torch.ops.aten.argsort(x, dim=1)))
        
        # 9. 其他算子
        print("\n" + "=" * 60)
        print("9. 其他算子")
        print("=" * 60)
        
        results.append(test_operator("fmod", lambda: torch.ops.aten.fmod(x, torch.ones_like(x) * 2.0)))
        results.append(test_operator("remainder", lambda: torch.ops.aten.remainder(x_int, torch.ones_like(x_int) * 3)))
        results.append(test_operator("zero_", lambda: torch.ops.aten.zero_(x.clone())))
        results.append(test_operator("fill_", lambda: torch.ops.aten.fill_(x.clone(), 5.0)))
        results.append(test_operator("lerp", lambda: torch.ops.aten.lerp(x, y, torch.ones(3, 4) * 0.5)))
        results.append(test_operator("addcmul", lambda: torch.ops.aten.addcmul(x, y, torch.ones_like(y), value=0.5)))
        results.append(test_operator("addcdiv", lambda: torch.ops.aten.addcdiv(x, y, torch.ones_like(y) + 0.1, value=0.5)))
        
        # 10. 嵌入算子
        print("\n" + "=" * 60)
        print("10. 嵌入算子")
        print("=" * 60)
        
        embedding_weight = torch.randn(10, 8)
        embedding_indices = torch.randint(0, 10, (3, 5))
        results.append(test_operator("embedding", lambda: torch.ops.aten.embedding(embedding_weight, embedding_indices)))
        
        # 统计结果
        print("\n" + "=" * 60)
        print("测试结果统计")
        print("=" * 60)
        
        total = len(results)
        passed = sum(1 for _, success, _ in results if success)
        failed = total - passed
        
        print(f"总计: {total} 个测试")
        print(f"通过: {passed} 个")
        print(f"失败: {failed} 个")
        print(f"通过率: {passed/total*100:.1f}%")
        
        if failed > 0:
            print("\n失败的测试:")
            for i, (name, success, _) in enumerate(results):
                if not success:
                    print(f"  测试 #{i+1}: {name}")
        
        return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
