#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试 maten.py 中新添加的算子实现
包括张量创建算子、索引查找算子等
"""

import sys
import os
import traceback
import torch
import numpy as np

# 添加项目根目录到路径
sys.path.append(os.path.abspath('.'))

import torch4ms


def test_operator(name, func, *args, **kwargs):
    """测试单个算子"""
    try:
        result = func(*args, **kwargs)
        print(f"[OK] {name}: 成功")
        if hasattr(result, 'shape'):
            print(f"  形状: {result.shape}, 类型: {type(result)}")
        elif isinstance(result, tuple):
            print(f"  返回元组，长度: {len(result)}")
            for i, r in enumerate(result):
                if hasattr(r, 'shape'):
                    print(f"    [{i}] 形状: {r.shape}, 类型: {type(r)}")
        return name, True, result
    except Exception as e:
        print(f"[FAIL] {name}: 失败 - {str(e)}")
        if '--verbose' in sys.argv:
            traceback.print_exc()
        return name, False, None


def main():
    """主测试函数"""
    print("=" * 70)
    print("测试 maten.py 中新添加的算子实现")
    print("=" * 70)
    
    env = torch4ms.default_env()
    with env:
        results = []
        
        # 1. 张量创建算子
        print("\n" + "=" * 70)
        print("1. 张量创建算子")
        print("=" * 70)
        
        results.append(test_operator("zeros(3, 4)", lambda: torch.ops.aten.zeros(3, 4)))
        results.append(test_operator("zeros((2, 3))", lambda: torch.ops.aten.zeros((2, 3))))
        results.append(test_operator("zeros(3, 4, dtype=torch.int32)", 
                                    lambda: torch.ops.aten.zeros(3, 4, dtype=torch.int32)))
        
        results.append(test_operator("ones(3, 4)", lambda: torch.ops.aten.ones(3, 4)))
        results.append(test_operator("ones((2, 3))", lambda: torch.ops.aten.ones((2, 3))))
        results.append(test_operator("ones(3, 4, dtype=torch.float64)", 
                                    lambda: torch.ops.aten.ones(3, 4, dtype=torch.float64)))
        
        x = torch.randn(3, 4)
        results.append(test_operator("full((3, 4), 5.0)", lambda: torch.ops.aten.full((3, 4), 5.0)))
        results.append(test_operator("full_like(x, 7.0)", lambda: torch.ops.aten.full_like(x, 7.0)))
        
        results.append(test_operator("empty(3, 4)", lambda: torch.ops.aten.empty(3, 4)))
        results.append(test_operator("empty_like(x)", lambda: torch.ops.aten.empty_like(x)))
        
        results.append(test_operator("arange(10)", lambda: torch.ops.aten.arange(10)))
        results.append(test_operator("arange(2, 10)", lambda: torch.ops.aten.arange(2, 10)))
        results.append(test_operator("arange(2, 10, 2)", lambda: torch.ops.aten.arange(2, 10, 2)))
        results.append(test_operator("arange(10, dtype=torch.float32)", 
                                    lambda: torch.ops.aten.arange(10, dtype=torch.float32)))
        
        results.append(test_operator("linspace(0, 10, 5)", lambda: torch.ops.aten.linspace(0, 10, 5)))
        results.append(test_operator("linspace(0, 1, 10)", lambda: torch.ops.aten.linspace(0, 1, 10)))
        
        # 2. 随机数生成算子
        print("\n" + "=" * 70)
        print("2. 随机数生成算子")
        print("=" * 70)
        
        results.append(test_operator("rand(3, 4)", lambda: torch.ops.aten.rand(3, 4)))
        results.append(test_operator("rand((2, 3))", lambda: torch.ops.aten.rand((2, 3))))
        
        results.append(test_operator("normal(0, 1, (3, 4))", 
                                    lambda: torch.ops.aten.normal(0, 1, (3, 4))))
        results.append(test_operator("normal(mean=5, std=2, size=(2, 3))", 
                                    lambda: torch.ops.aten.normal(mean=5, std=2, size=(2, 3))))
        
        # 3. 索引和查找算子
        print("\n" + "=" * 70)
        print("3. 索引和查找算子")
        print("=" * 70)
        
        x_nonzero = torch.tensor([[0, 1, 0], [2, 0, 3], [0, 0, 4]])
        results.append(test_operator("nonzero(x)", 
                                    lambda: torch.ops.aten.nonzero(x_nonzero)))
        results.append(test_operator("nonzero(x, as_tuple=True)", 
                                    lambda: torch.ops.aten.nonzero(x_nonzero, as_tuple=True)))
        
        x_unique = torch.tensor([1, 1, 2, 2, 3, 1, 1, 2])
        results.append(test_operator("unique_consecutive(x)", 
                                    lambda: torch.ops.aten.unique_consecutive(x_unique)))
        results.append(test_operator("unique_consecutive(x, return_inverse=True)", 
                                    lambda: torch.ops.aten.unique_consecutive(x_unique, return_inverse=True)))
        results.append(test_operator("unique_consecutive(x, return_counts=True)", 
                                    lambda: torch.ops.aten.unique_consecutive(x_unique, return_counts=True)))
        
        x_bincount = torch.tensor([1, 2, 2, 3, 3, 3])
        results.append(test_operator("bincount(x)", 
                                    lambda: torch.ops.aten.bincount(x_bincount)))
        results.append(test_operator("bincount(x, minlength=5)", 
                                    lambda: torch.ops.aten.bincount(x_bincount, minlength=5)))
        
        boundaries = torch.tensor([1.0, 3.0, 5.0, 7.0])
        input_bucketize = torch.tensor([0.5, 2.0, 4.0, 6.0, 8.0])
        results.append(test_operator("bucketize(input, boundaries)", 
                                    lambda: torch.ops.aten.bucketize(input_bucketize, boundaries)))
        results.append(test_operator("bucketize(input, boundaries, right=True)", 
                                    lambda: torch.ops.aten.bucketize(input_bucketize, boundaries, right=True)))
        
        sorted_seq = torch.tensor([1.0, 3.0, 5.0, 7.0])
        search_values = torch.tensor([0.5, 2.0, 4.0, 6.0, 8.0])
        results.append(test_operator("searchsorted(sorted_seq, search_values)", 
                                    lambda: torch.ops.aten.searchsorted(sorted_seq, search_values)))
        results.append(test_operator("searchsorted(sorted_seq, search_values, right=True)", 
                                    lambda: torch.ops.aten.searchsorted(sorted_seq, search_values, right=True)))
        
        # 4. 其他实用算子
        print("\n" + "=" * 70)
        print("4. 其他实用算子")
        print("=" * 70)
        
        x_unfold = torch.randn(5, 3, 10)
        results.append(test_operator("unfold(x, dim=2, size=3, step=2)", 
                                    lambda: torch.ops.aten.unfold(x_unfold, dimension=2, size=3, step=2)))
        
        x_chunk = torch.randn(10, 3)
        results.append(test_operator("unsafe_chunk(x, chunks=3, dim=0)", 
                                    lambda: torch.ops.aten.unsafe_chunk(x_chunk, chunks=3, dim=0)))
        
        # 5. 数值验证测试
        print("\n" + "=" * 70)
        print("5. 数值验证测试")
        print("=" * 70)
        
        # 测试zeros
        zeros_result = torch.ops.aten.zeros(3, 4)
        if hasattr(zeros_result, 'mindspore'):
            ms_zeros = zeros_result.mindspore()
            if hasattr(ms_zeros, 'asnumpy'):
                np_zeros = ms_zeros.asnumpy()
                if np.allclose(np_zeros, 0):
                    print("[OK] zeros数值验证: 通过")
                else:
                    print("[FAIL] zeros数值验证: 失败 - 值不全为0")
        
        # 测试ones
        ones_result = torch.ops.aten.ones(3, 4)
        if hasattr(ones_result, 'mindspore'):
            ms_ones = ones_result.mindspore()
            if hasattr(ms_ones, 'asnumpy'):
                np_ones = ms_ones.asnumpy()
                if np.allclose(np_ones, 1):
                    print("[OK] ones数值验证: 通过")
                else:
                    print("[FAIL] ones数值验证: 失败 - 值不全为1")
        
        # 测试arange
        arange_result = torch.ops.aten.arange(5)
        if hasattr(arange_result, 'mindspore'):
            ms_arange = arange_result.mindspore()
            if hasattr(ms_arange, 'asnumpy'):
                np_arange = ms_arange.asnumpy()
                expected = np.array([0, 1, 2, 3, 4])
                if np.allclose(np_arange, expected):
                    print("[OK] arange数值验证: 通过")
                else:
                    print(f"[FAIL] arange数值验证: 失败 - 期望{expected}, 得到{np_arange}")
        
        # 测试full
        full_result = torch.ops.aten.full((2, 3), 5.0)
        if hasattr(full_result, 'mindspore'):
            ms_full = full_result.mindspore()
            if hasattr(ms_full, 'asnumpy'):
                np_full = ms_full.asnumpy()
                if np.allclose(np_full, 5.0):
                    print("[OK] full数值验证: 通过")
                else:
                    print("[FAIL] full数值验证: 失败 - 值不全为5.0")
        
        # 统计结果
        print("\n" + "=" * 70)
        print("测试结果统计")
        print("=" * 70)
        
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
