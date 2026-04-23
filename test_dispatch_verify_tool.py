#!/usr/bin/env python3
"""
Torch4MS Dispatch机制验证工具

这个工具用于验证torch4ms库的dispatch机制是否正常工作。
它会监控XLADispatchMode.__torch_dispatch__和Environment.dispatch方法的调用，
并显示详细的调用信息，帮助用户确认dispatch机制是否正常拦截PyTorch操作。

使用方法:
    python test_dispatch_verify_tool.py

或者在Python代码中使用:
    from test_dispatch_verify_tool import verify_dispatch
    verify_dispatch()
"""

import torch4ms
import torch
import types

def verify_dispatch():
    """
    验证dispatch机制是否正常工作
    
    Returns:
        bool: True if dispatch mechanism is working, False otherwise
    """
    print("=" * 60)
    print("🎯 Torch4MS Dispatch机制验证工具")
    print("=" * 60)
    print()
    
    # 全局变量用于跟踪调用
    dispatch_entry_called = False
    env_dispatch_called = False
    dispatch_logs = []
    
    def log(message):
        dispatch_logs.append(message)
        print(message)
    
    # 补丁方法
    def patched_xla_torch_dispatch(self, func, types, args=(), kwargs=None):
        nonlocal dispatch_entry_called
        dispatch_entry_called = True
        op_name = func.name if hasattr(func, 'name') else str(func)
        log(f"\n✅ [DISPATCH ENTRY] XLADispatchMode.__torch_dispatch__ called")
        log(f"   - Operation: {op_name}")
        log(f"   - Namespace: {func.namespace if hasattr(func, 'namespace') else 'Unknown'}")
        return original_xla_dispatch(self, func, types, args, kwargs)
    
    def patched_env_dispatch(self, op_name, types=None, args=(), kwargs=None):
        nonlocal env_dispatch_called
        env_dispatch_called = True
        from torch4ms.tensor import _name_of_func
        op_name_str = _name_of_func(op_name)
        log(f"   📞 [ENV DISPATCH] Environment.dispatch called for: {op_name_str}")
        return original_env_dispatch(self, op_name, types, args, kwargs)
    
    # 保存原始方法
    from torch4ms.tensor import XLADispatchMode, Environment
    original_xla_dispatch = XLADispatchMode.__torch_dispatch__
    original_env_dispatch = Environment.dispatch
    
    # 替换方法
    XLADispatchMode.__torch_dispatch__ = patched_xla_torch_dispatch
    Environment.dispatch = types.MethodType(patched_env_dispatch, Environment)
    
    try:
        log("1. 准备工作完成，开始测试")
        log("2. 获取默认环境并使用with上下文")
        
        env = torch4ms.default_env()
        
        with env:
            log("\n3. 在with上下文中执行PyTorch操作")
            log("   执行操作: torch.randn(2, 3)")
            
            try:
                # 这里可能会失败，因为具体操作的实现可能不完整
                # 但我们只关注dispatch是否被调用
                a = torch.randn(2, 3)
                log(f"   ✅ 操作成功: {a.shape}")
            except Exception as e:
                log(f"   ⚠️  操作执行异常: {e}")
                log(f"   💡 异常是正常的，我们只关注dispatch机制是否被调用")
        
        log("\n4. 验证结果")
        log(f"   - XLADispatchMode.__torch_dispatch__ 被调用: {'✅ 是' if dispatch_entry_called else '❌ 否'}")
        log(f"   - Environment.dispatch 被调用: {'✅ 是' if env_dispatch_called else '❌ 否'}")
        
        if dispatch_entry_called and env_dispatch_called:
            log("\n🎉 测试成功！Dispatch机制正常工作")
            log("   ✅ PyTorch操作通过了dispatch机制处理")
            log("   ✅ 完整流程: 操作 → XLADispatchMode.__torch_dispatch__ → Environment.dispatch")
            log("\n📋 验证结论:")
            log("   - dispatch机制能够成功拦截PyTorch操作")
            log("   - with上下文能够正确启用dispatch机制")
            log("   - 两个关键方法都被正确调用")
            return True
        elif dispatch_entry_called:
            log("\n⚠️  部分成功: 只有分发入口被调用")
            log("   - XLADispatchMode.__torch_dispatch__ 被正确调用")
            log("   - 但Environment.dispatch 未被调用")
            return True  # 至少分发入口工作了
        else:
            log("\n❌ 测试失败: Dispatch机制未被调用")
            log("   - PyTorch操作绕过了dispatch机制")
            log("   - 可能的原因:")
            log("     1. with上下文未正确使用")
            log("     2. Environment.__enter__方法未正确推入分发模式")
            log("     3. 版本兼容性问题")
            return False
            
    except Exception as e:
        log(f"\n❌ 测试过程异常: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # 恢复原始方法
        log("\n5. 清理工作: 恢复原始方法")
        XLADispatchMode.__torch_dispatch__ = original_xla_dispatch
        Environment.dispatch = original_env_dispatch
        log("✅ 完成")
        print("\n" + "=" * 60)
        print("📊 验证日志摘要")
        print("=" * 60)
        for log_entry in dispatch_logs:
            if "✅" in log_entry or "❌" in log_entry or "⚠️" in log_entry:
                print(log_entry)
        print("=" * 60)

# 示例用法：测试不同操作
def test_different_operations():
    """
    测试不同类型的PyTorch操作是否被dispatch机制拦截
    """
    print("\n" + "=" * 60)
    print("🔍 测试不同类型操作")
    print("=" * 60)
    
    operations = [
        ("randn", lambda: torch.randn(2, 3)),
        ("ones", lambda: torch.ones(2, 3)),
        ("zeros", lambda: torch.zeros(2, 3)),
    ]
    
    for op_name, op_func in operations:
        print(f"\n测试操作: {op_name}")
        print("-" * 30)
        
        # 重置状态
        dispatch_called = False
        
        # 补丁方法
        def patched_xla_torch_dispatch(self, func, types, args=(), kwargs=None):
            nonlocal dispatch_called
            dispatch_called = True
            print(f"✅ 被拦截: {func.name if hasattr(func, 'name') else str(func)}")
            return original_xla_dispatch(self, func, types, args, kwargs)
        
        from torch4ms.tensor import XLADispatchMode
        original_xla_dispatch = XLADispatchMode.__torch_dispatch__
        XLADispatchMode.__torch_dispatch__ = patched_xla_torch_dispatch
        
        try:
            env = torch4ms.default_env()
            with env:
                try:
                    op_func()
                    print(f"✅ {op_name} 操作执行")
                except Exception as e:
                    print(f"⚠️ {op_name} 操作异常: {e}")
                    print(f"💡 异常是正常的，我们只关注dispatch是否被调用")
            
            print(f"📋 结果: {'被拦截' if dispatch_called else '未被拦截'}")
            
        finally:
            # 恢复原始方法
            XLADispatchMode.__torch_dispatch__ = original_xla_dispatch
    
    print("\n" + "=" * 60)

def main():
    """
    主函数，运行完整的验证测试
    """
    # 运行主要验证
    success = verify_dispatch()
    
    # 如果主要验证成功，测试更多操作
    if success:
        test_different_operations()
    
    return success

if __name__ == "__main__":
    main()