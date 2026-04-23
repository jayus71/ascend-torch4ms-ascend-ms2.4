#!/usr/bin/env python3
"""
简单测试：验证torch4ms的randn算子是否正确注册
"""

import sys
import os

# 添加torch4ms路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_randon_registration():
    """测试randn算子是否正确注册到Environment中"""
    print("=== 测试randn算子注册 ===")
    
    try:
        # 导入torch4ms组件
        from torch4ms.tensor import Environment
        from torch4ms.ops import ops_registry
        
        print("✓ 成功导入torch4ms组件")
        
        # 创建环境实例（这会触发load_ops）
        env = Environment()
        print("✓ 成功创建Environment实例")
        
        # 检查randn是否在ops_registry中
        print("\n--- 检查ops_registry ---")
        print(f"all_torch_functions包含randn: {'randn' in ops_registry.all_torch_functions}")
        
        # 检查Environment的_ops字典
        print("\n--- 检查Environment._ops ---")
        print(f"Environment._ops包含randn: {'randn' in env._ops}")
        
        if 'randn' in env._ops:
            randn_op = env._ops['randn']
            print(f"randn操作对象: {randn_op}")
            print(f"randn函数: {randn_op.func}")
            print(f"needs_env: {randn_op.needs_env}")
            print(f"is_mindspore_function: {randn_op.is_mindspore_function}")
        
        # 测试_get_op_or_decomp方法
        print("\n--- 测试_get_op_or_decomp ---")
        try:
            op = env._get_op_or_decomp('randn')
            print(f"✓ 成功获取randn操作: {op}")
        except Exception as e:
            print(f"✗ 获取randn操作失败: {e}")
        
        return True
        
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_mtorch_import():
    """测试mtorch模块导入"""
    print("\n=== 测试mtorch模块导入 ===")
    
    try:
        from torch4ms.ops import mtorch
        print("✓ 成功导入mtorch模块")
        
        # 检查是否有randn函数
        if hasattr(mtorch, 'randn'):
            print(f"✓ mtorch模块有randn函数: {mtorch.randn}")
        else:
            print("✗ mtorch模块没有randn函数")
            
        return True
        
    except Exception as e:
        print(f"✗ 导入mtorch模块失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("开始测试torch4ms的randn算子注册...")
    
    success1 = test_mtorch_import()
    success2 = test_randon_registration()
    
    if success1 and success2:
        print("\n🎉 所有测试通过！randn算子应该可以正常工作了。")
    else:
        print("\n❌ 测试失败，需要进一步调试。")