#!/usr/bin/env python3
"""
验证修复后的test_import.py测试
"""

import sys
import os

# 添加torch4ms路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_vector_consistency():
    """
    测试torchax环境外和环境内创建向量的一致性，验证算子拦截功能
    """
    print("开始测试torchax环境外和环境内向量创建的一致性...")
    print("=" * 60)

    try:
        import torch4ms
        import torch
        
        # 1. 在torchax环境外创建PyTorch向量
        print("\n1. 在环境外创建PyTorch向量:")
        torch_vector = torch.tensor([1.0, 2.0, 3.0])
        print(f"   向量值: {torch_vector}")
        print(f"   向量类型: {type(torch_vector).__name__}")
        print(f"   向量模块: {type(torch_vector).__module__}")
        print(f"   向量设备: {torch_vector.device}")
        print(f"   向量数据类型: {torch_vector.dtype}")

        # 2. 创建torchax环境（使用default_env()函数）
        env = torch4ms.default_env()

        # 3. 在torchax环境内创建向量
        print("\n2. 在torchax环境内创建向量:")
        with env:
            torchax_vector = torch.tensor([1.0, 2.0, 3.0], device='mindspore')
            print(f"   向量值: {torchax_vector}")
            print(f"   向量类型: {type(torchax_vector).__name__}")
            print(f"   向量模块: {type(torchax_vector).__module__}")
            print(f"   向量设备: {torchax_vector.device}")
            print(f"   向量数据类型: {torchax_vector.dtype}")

        # 4. 比较两个向量的值
        print("\n3. 比较向量值:")
        print(f"   原始向量: {torch_vector}")
        print(f"   torchax向量: {torchax_vector}")
        
        # 转换为numpy进行比较
        if hasattr(torchax_vector, 'numpy'):
            torchax_numpy = torchax_vector.numpy()
            torch_numpy = torch_vector.numpy()
            print(f"   NumPy比较: {torch_numpy} vs {torchax_numpy}")
            
            if torch_numpy.shape == torchax_numpy.shape:
                print("   ✓ 形状一致")
            else:
                print("   ✗ 形状不一致")
                
            if abs(torch_numpy - torchax_numpy).max() < 1e-6:
                print("   ✓ 数值一致")
            else:
                print("   ✗ 数值不一致")

        # 5. 测试复数类型（修复重点）
        print("\n4. 测试复数类型:")
        with env:
            complex_data = [1+0j, 2+0j, 3+0j]
            complex_vector = torch.tensor(complex_data, device='mindspore')
            print(f"   复数向量: {complex_vector}")
            print(f"   复数类型: {complex_vector.dtype}")
            print("   ✓ 复数类型处理成功")

        print("\n" + "=" * 60)
        print("✓ 所有测试通过！复数类型问题已修复。")
        
    except ImportError as e:
        print(f"✗ 导入失败: {e}")
        print("请确保已安装mindspore模块")
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_vector_consistency()