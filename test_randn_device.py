#!/usr/bin/env python3
"""
测试torch.randn的device参数支持
"""

import torch
import torch4ms
from torch4ms import enable_globally, disable_globally

def test_randn_device():
    """测试torch.randn的device参数"""
    print("===== 测试torch.randn的device参数 =====")
    
    # 启用全局模式
    enable_globally(mode="mindspore")
    
    try:
        # 测试1: 不指定device
        print("1. 测试不指定device:")
        x1 = torch.randn(2, 3)
        print(f"   类型: {type(x1).__name__}")
        print(f"   模块: {type(x1).__module__}")
        print()

        # 测试2: 指定device='mindspore'
        print("2. 测试device='mindspore':")
        x2 = torch.randn(2, 3, device='mindspore')
        print(f"   值: {x2}")
        print(f"   类型: {type(x2).__name__}")
        print(f"   模块: {type(x2).__module__}")
        print(f"   向量数据类型: {x2.dtype}")
        print()

        # 测试3: 指定device='privateuseone'
        # print("3. 测试device='privateuseone':")
        # x3 = torch.randn(2, 3, device='privateuseone')
        # print(f"   类型: {type(x3).__name__}")
        # print(f"   模块: {type(x3).__module__}")
        # print()

        # 测试4: 指定device='cpu'
        print("4. 测试device='cpu':")
        x4 = torch.randn(2, 3, device='cpu')
        print(f"   类型: {type(x4).__name__}")
        print(f"   模块: {type(x4).__module__}")
        print()

        # 测试5: 验证功能正确性
        print("5. 验证功能正确性:")
        if hasattr(x2, 'mindspore'):
            ms_tensor = x2.mindspore()
            print(f"   MindSpore张量形状: {ms_tensor.shape}")
            print(f"   MindSpore张量类型: {type(ms_tensor).__name__}")

        # 测试基本运算
        y = torch.randn(2, 3, device='mindspore')
        z = x2 + y
        print(f"   运算结果类型: {type(z).__name__}")
        print(f"   运算结果形状: {z.shape}")
        
    finally:
        # 禁用全局模式
        disable_globally()
    
    print("测试完成！")

if __name__ == "__main__":
    test_randn_device()