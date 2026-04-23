import torch4ms
import torch
import types

# 全局变量用于跟踪dispatch调用
dispatch_entry_called = False

# 保存原始方法
original_xla_dispatch = None

# 补丁XLADispatchMode.__torch_dispatch__方法 - 只关注是否被调用
def patched_xla_torch_dispatch(self, func, types, args=(), kwargs=None):
    global dispatch_entry_called
    dispatch_entry_called = True
    
    # 获取操作名称
    op_name_str = func.name if hasattr(func, 'name') else str(func)
    print(f"\n✅ [DISPATCH VERIFIED] XLADispatchMode.__torch_dispatch__ called for: {op_name_str}")
    print(f"   - Namespace: {func.namespace if hasattr(func, 'namespace') else 'Unknown'}")
    print(f"   - Args: {args}")
    
    # 调用原始方法
    return original_xla_dispatch(self, func, types, args, kwargs)

# 简单测试dispatch机制
def test_dispatch_simple():
    print("=== Dispatch机制简单验证测试 ===")
    print("目标: 确保在正确的上下文中PyTorch操作通过dispatch机制处理")
    print()
    
    # 1. 准备工作：替换关键方法
    print("1. 准备工作：替换XLADispatchMode.__torch_dispatch__方法")
    
    from torch4ms.tensor import XLADispatchMode
    global original_xla_dispatch
    original_xla_dispatch = XLADispatchMode.__torch_dispatch__
    XLADispatchMode.__torch_dispatch__ = patched_xla_torch_dispatch
    
    try:
        # 2. 重置状态
        global dispatch_entry_called
        dispatch_entry_called = False
        
        print("\n2. 使用with上下文启用环境")
        env = torch4ms.default_env()
        
        with env:
            print("\n3. 执行测试操作")
            print("   操作: 创建随机张量 (torch.randn)")
            
            try:
                a = torch.randn(2, 3)
                print(f"   ✅ 操作成功: {a.shape}")
            except Exception as e:
                print(f"   ⚠️  操作异常: {e}")
                print(f"   💡 异常是正常的，我们只关注dispatch是否被调用")
        
        # 4. 验证结果
        print("\n4. 验证结果")
        if dispatch_entry_called:
            print("   ✅ 测试成功: Dispatch机制确实被调用了！")
            print("   ✅ 证明: PyTorch操作通过了XLADispatchMode.__torch_dispatch__处理")
            return True
        else:
            print("   ❌ 测试失败: Dispatch机制未被调用！")
            return False
            
    except Exception as e:
        print(f"\n❌ 测试异常: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # 恢复原始方法
        print("\n5. 清理工作: 恢复原始方法")
        XLADispatchMode.__torch_dispatch__ = original_xla_dispatch
        print("   ✅ 完成")

# 主测试函数
def run_all_tests():
    print("🚀 开始运行Dispatch机制简单验证测试")
    print("=" * 50)
    
    # 运行简单测试
    test_passed = test_dispatch_simple()
    
    print("\n" + "=" * 50)
    print("📋 测试总结")
    print(f"   dispatch机制验证: {'✅ 通过' if test_passed else '❌ 失败'}")
    
    if test_passed:
        print("\n🎉 测试成功: Dispatch机制正常工作！")
        print("📋 结论:")
        print("   - PyTorch操作在with上下文中确实通过了dispatch机制处理")
        print("   - 修复后的Environment类正确推入了PyTorch分发模式")
        print("   - dispatch机制能够成功拦截PyTorch操作")
        return True
    else:
        print("\n❌ 测试失败: Dispatch机制未正常工作")
        return False

if __name__ == "__main__":
    run_all_tests()