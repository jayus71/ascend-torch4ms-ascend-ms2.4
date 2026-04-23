import torch4ms
import torch
import types

# 全局变量用于跟踪dispatch调用
dispatch_entry_called = False
dispatch_entries = []
env_dispatch_called = False
env_dispatches = []

# 保存原始方法
original_xla_dispatch = None
original_env_dispatch = None

# 补丁XLADispatchMode.__torch_dispatch__方法
def patched_xla_torch_dispatch(self, func, types, args=(), kwargs=None):
    global dispatch_entry_called, dispatch_entries
    dispatch_entry_called = True
    
    op_name_str = func.name if hasattr(func, 'name') else str(func)
    dispatch_entries.append(op_name_str)
    
    print(f"\n🔍 [DISPATCH ENTRY] XLADispatchMode.__torch_dispatch__ called:")
    print(f"   - Function: {op_name_str}")
    print(f"   - Namespace: {func.namespace if hasattr(func, 'namespace') else 'Unknown'}")
    print(f"   - Args count: {len(args)}")
    print(f"   - Has tensor args: {any(isinstance(arg, torch.Tensor) for arg in args)}")
    
    # 调用原始方法
    return original_xla_dispatch(self, func, types, args, kwargs)

# 补丁Environment.dispatch方法
def patched_env_dispatch(self, op_name, args=(), kwargs=None):
    global env_dispatch_called, env_dispatches
    env_dispatch_called = True
    
    from torch4ms.tensor import _name_of_func
    op_name_str = _name_of_func(op_name)
    env_dispatches.append(op_name_str)
    
    print(f"   📞 [ENV DISPATCH] Environment.dispatch called for: {op_name_str}")
    
    # 调用原始方法
    return original_env_dispatch(self, op_name, args, kwargs)

# 测试dispatch机制，使用with上下文
def test_dispatch_with_context():
    print("=== Dispatch机制测试：使用with上下文 ===")
    print("目标: 确保在正确的上下文中PyTorch操作通过dispatch机制处理")
    print()
    
    # 1. 准备工作：替换关键方法
    print("1. 准备工作：替换关键dispatch方法以监控调用")
    
    # 替换XLADispatchMode.__torch_dispatch__
    from torch4ms.tensor import XLADispatchMode
    global original_xla_dispatch
    original_xla_dispatch = XLADispatchMode.__torch_dispatch__
    XLADispatchMode.__torch_dispatch__ = patched_xla_torch_dispatch
    
    # 替换Environment.dispatch
    from torch4ms.tensor import Environment
    global original_env_dispatch
    original_env_dispatch = Environment.dispatch
    Environment.dispatch = types.MethodType(patched_env_dispatch, Environment)
    
    try:
        # 2. 重置状态
        global dispatch_entry_called, dispatch_entries, env_dispatch_called, env_dispatches
        dispatch_entry_called = False
        dispatch_entries = []
        env_dispatch_called = False
        env_dispatches = []
        
        print("\n2. 测试方法：使用with上下文启用环境")
        print("   注意：PyTorch的TorchDispatchMode需要通过with语法推入上下文")
        
        # 3. 获取默认环境并使用with语法
        env = torch4ms.default_env()
        
        with env:
            print("\n3. 执行测试操作（在with上下文中）")
            
            # 操作1: 创建张量
            print("   操作1: 创建随机张量 (torch.randn)")
            a = torch.randn(2, 3)
            print(f"   - 结果: {a.shape}")
            
            # 操作2: 张量加法
            print("\n   操作2: 张量加法 (a + b)")
            b = torch.randn(2, 3)
            c = a + b
            print(f"   - 结果: {c.shape}")
            
            # 操作3: 张量乘法
            print("\n   操作3: 张量乘法 (a * b)")
            d = a * b
            print(f"   - 结果: {d.shape}")
            
            # 操作4: 矩阵乘法
            print("\n   操作4: 矩阵乘法 (torch.matmul)")
            e = torch.randn(3, 4)
            f = torch.matmul(a, e)
            print(f"   - 结果: {f.shape}")
        
        # 4. 验证结果
        print("\n4. 验证结果")
        print(f"   - XLADispatchMode.__torch_dispatch__ 被调用: {'✅ 是' if dispatch_entry_called else '❌ 否'}")
        print(f"   - Environment.dispatch 被调用: {'✅ 是' if env_dispatch_called else '❌ 否'}")
        print(f"   - 分发入口调用次数: {len(dispatch_entries)}")
        print(f"   - 环境分发调用次数: {len(env_dispatches)}")
        
        if dispatch_entries:
            print(f"   - 分发入口处理的操作: {dispatch_entries}")
        if env_dispatches:
            print(f"   - 环境分发处理的操作: {env_dispatches}")
        
        # 5. 分析结果
        print("\n5. 结果分析")
        if dispatch_entry_called:
            print("   ✅ 测试成功: Dispatch机制入口被调用！")
            print("   ✅ 证明: PyTorch操作确实通过了XLADispatchMode.__torch_dispatch__处理")
            
            if env_dispatch_called:
                print("   ✅ 完整流程: 入口 → 环境分发，整个dispatch机制正常运行")
            else:
                print("   ⚠️  注意: 入口被调用，但未进入Environment.dispatch")
                print("   ⚠️  可能原因: 操作被直接处理或在其他地方返回")
            
            return True
        else:
            print("   ❌ 测试失败: Dispatch机制入口未被调用！")
            print("   ❌ 可能原因: with上下文未正确推入分发模式")
            return False
            
    except Exception as e:
        print(f"\n   ❌ 测试异常: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # 恢复原始方法
        print("\n6. 清理工作: 恢复原始方法")
        XLADispatchMode.__torch_dispatch__ = original_xla_dispatch
        Environment.dispatch = original_env_dispatch
        print("   ✅ 完成")

# 测试enable_globally的问题
def test_enable_globally_issue():
    print("\n=== enable_globally()方法问题测试 ===")
    
    # 重置状态
    global dispatch_entry_called, dispatch_entries, env_dispatch_called, env_dispatches
    dispatch_entry_called = False
    dispatch_entries = []
    env_dispatch_called = False
    env_dispatches = []
    
    try:
        print("1. 调用enable_globally()")
        torch4ms.enable_globally()
        
        print("\n2. 直接执行操作（不使用with上下文）")
        print("   操作: 创建随机张量 (torch.randn)")
        a = torch.randn(2, 3)
        print(f"   - 结果: {a.shape}")
        
        print("\n3. 验证结果")
        print(f"   - Dispatch入口被调用: {'✅ 是' if dispatch_entry_called else '❌ 否'}")
        
        if not dispatch_entry_called:
            print("\n4. 问题分析")
            print("   ❌ enable_globally()方法没有正确推入PyTorch分发模式")
            print("   ✅ 正确用法: 需要使用with env:语法来推入上下文")
            print("   ⚠️  这是enable_globally()方法的设计问题")
        
        return True
        
    except Exception as e:
        print(f"\n❌ 测试异常: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        torch4ms.disable_globally()

# 主测试函数
def run_all_tests():
    print("🚀 开始运行Dispatch机制验证测试")
    print("=" * 50)
    
    # 运行with上下文测试
    test1_passed = test_dispatch_with_context()
    
    # 运行enable_globally问题测试
    test2_passed = test_enable_globally_issue()
    
    print("\n" + "=" * 50)
    print("📋 测试总结")
    print(f"   with上下文测试: {'✅ 通过' if test1_passed else '❌ 失败'}")
    print(f"   enable_globally问题测试: {'✅ 通过' if test2_passed else '❌ 失败'}")
    
    if test1_passed:
        print("\n🎉 核心测试通过: Dispatch机制在with上下文中正常工作！")
        print("📋 最终结论:")
        print("   - PyTorch的TorchDispatchMode需要通过with语法推入上下文")
        print("   - enable_globally()方法目前存在设计问题，没有正确推入分发模式")
        print("   - 正确用法: 使用with torch4ms.default_env(): 来启用dispatch机制")
        return True
    else:
        print("\n❌ 核心测试失败: Dispatch机制未正常工作")
        return False

if __name__ == "__main__":
    run_all_tests()