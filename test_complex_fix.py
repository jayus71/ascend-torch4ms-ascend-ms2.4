#!/usr/bin/env python3
"""
测试修复后的tensor函数是否能正确处理复数类型
"""

import sys
import os

# 添加torch4ms路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_complex_types():
    """测试复数类型处理"""
    try:
        import torch4ms
        import torch
        
        print("成功导入torch4ms和torch")
        
        # 创建torchax环境
        env = torch4ms.default_env()
        
        # 测试不同的数据类型
        test_cases = [
            ([1.0, 2.0, 3.0], "float"),
            ([1, 2, 3], "int"),
            ([True, False, True], "bool"),
            ([1+0j, 2+0j, 3+0j], "complex"),
        ]
        
        for data, desc in test_cases:
            print(f"\n测试 {desc} 类型: {data}")
            try:
                with env:
                    result = torch.tensor(data, device='mindspore')
                    print(f"✓ 成功创建 {desc} 张量: {result}")
                    print(f"  类型: {type(result)}")
                    print(f"  数据类型: {result.dtype}")
            except Exception as e:
                print(f"✗ 创建 {desc} 张量失败: {e}")
                
    except ImportError as e:
        print(f"导入失败: {e}")
    except Exception as e:
        print(f"测试失败: {e}")

if __name__ == "__main__":
    test_complex_types()