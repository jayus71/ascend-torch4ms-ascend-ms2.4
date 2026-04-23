#!/usr/bin/env python3
"""
检查MindSpore numpy模块中可用的复数类型
"""

import sys
import os

# 添加torch4ms路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def check_mindspore_complex_types():
    """检查MindSpore numpy模块中的复数类型"""
    try:
        import mindspore.numpy as mnp
        print("成功导入mindspore.numpy")
        
        # 检查所有包含'complex'的属性
        complex_attrs = [attr for attr in dir(mnp) if 'complex' in attr.lower()]
        print(f"包含'complex'的属性: {complex_attrs}")
        
        # 检查具体的复数类型
        for attr in complex_attrs:
            try:
                obj = getattr(mnp, attr)
                print(f"mnp.{attr}: {obj}")
            except Exception as e:
                print(f"无法访问mnp.{attr}: {e}")
        
        # 检查常用的复数类型
        common_types = ['complex64', 'complex128', 'complex32', 'complex']
        for type_name in common_types:
            if hasattr(mnp, type_name):
                print(f"✓ mnp.{type_name} 存在: {getattr(mnp, type_name)}")
            else:
                print(f"✗ mnp.{type_name} 不存在")
        
        # 检查mindspore模块中的复数类型
        try:
            import mindspore as ms
            print(f"\n检查mindspore模块:")
            ms_complex_attrs = [attr for attr in dir(ms) if 'complex' in attr.lower()]
            print(f"mindspore中包含'complex'的属性: {ms_complex_attrs}")
            
            for attr in ms_complex_attrs:
                try:
                    obj = getattr(ms, attr)
                    print(f"ms.{attr}: {obj}")
                except Exception as e:
                    print(f"无法访问ms.{attr}: {e}")
                    
        except ImportError:
            print("无法导入mindspore")
            
    except ImportError as e:
        print(f"无法导入mindspore.numpy: {e}")

if __name__ == "__main__":
    check_mindspore_complex_types()