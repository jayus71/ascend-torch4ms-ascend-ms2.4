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
    print(f"   - Types: {types}")
    print(f"   - Args count: {len(args)}")
    print(f"   - Kwargs: {kwargs}")
    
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

# 测试dispatch机制的入口点
def test_dispatch_entry_points():
    print("=== Dispatch机制入口点测试 ===")
    print("目标: 确保PyTorch操作确实通过XLADispatchMode.__torch_dispatch__处理")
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
        
        # 3. 启用全局环境
        print("\n2. 启用torch4ms全局环境")
        torch4ms.enable_globally()
        
        # 4. 执行测试操作
        print("\n3. 执行测试操作")
        
        # 操作1: 创建张量
        print("   操作1: 创建随机张量 (torch.randn)")
        a = torch.randn(2, 3)
        print(f"   - 结果: {a.shape}")
        
        # 操作2: 张量加法
        print("\n   操作2: 张量加法 (a + b)")
        b = torch.randn(2, 3)
        c = a + b
        print(f"   - 结果: {c.shape}")
        
        # 操作3: 矩阵乘法
        print("\n   操作3: 矩阵乘法 (torch.matmul)")
        d = torch.randn(3, 4)
        e = torch.matmul(a, d)
        print(f"   - 结果: {e.shape}")
        
        # 5. 验证结果
        print("\n4. 验证结果")
        print(f"   - XLADispatchMode.__torch_dispatch__ 被调用: {'✅ 是' if dispatch_entry_called else '❌ 否'}")
        print(f"   - Environment.dispatch 被调用: {'✅ 是' if env_dispatch_called else '❌ 否'}")
        print(f"   - 分发入口调用次数: {len(dispatch_entries)}")
        print(f"   - 环境分发调用次数: {len(env_dispatches)}")
        
        if dispatch_entries:
            print(f"   - 分发入口处理的操作: {dispatch_entries}")
        if env_dispatches:
            print(f"   - 环境分发处理的操作: {env_dispatches}")
        
        # 6. 分析结果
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
            print("   ❌ 证明: PyTorch操作绕过了dispatch机制，直接执行")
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
        torch4ms.disable_globally()
        print("   ✅ 完成")

# 测试不同类型的操作
def test_different_operations():
    print("\n=== 不同类型操作测试 ===")
    
    operations = [
        ("randn", lambda: torch.randn(2, 3)),
        ("add", lambda: torch.randn(2, 3) + torch.randn(2, 3)),
        ("mul", lambda: torch.randn(2, 3) * torch.randn(2, 3)),
        ("matmul", lambda: torch.matmul(torch.randn(2, 3), torch.randn(3, 4))),
        ("transpose", lambda: torch.randn(2, 3).transpose(0, 1)),
        ("relu", lambda: torch.relu(torch.randn(2, 3))),
        ("sum", lambda: torch.sum(torch.randn(2, 3))),
        ("mean", lambda: torch.mean(torch.randn(2, 3))),
    ]
    
    try:
        # 重置状态
        global dispatch_entry_called, dispatch_entries, env_dispatch_called, env_dispatches
        dispatch_entry_called = False
        dispatch_entries = []
        env_dispatch_called = False
        env_dispatches = []
        
        torch4ms.enable_globally()
        
        results = []
        for op_name, op_func in operations:
            print(f"\n测试 {op_name} 操作:")
            
            # 重置单次操作的状态
            op_dispatch_called = dispatch_entry_called
            op_env_called = env_dispatch_called
            
            try:
                result = op_func()
                print(f"   - 结果: {result.shape if hasattr(result, 'shape') else type(result)}")
                
                # 检查是否有新的dispatch调用
                new_dispatch = dispatch_entry_called and not op_dispatch_called
                new_env = env_dispatch_called and not op_env_called
                
                if new_dispatch:
                    print(f"   ✅ 触发了dispatch入口")
                    results.append((op_name, True))
                else:
                    print(f"   ❌ 未触发dispatch入口")
                    results.append((op_name, False))
                    
            except Exception as e:
                print(f"   ⚠️  操作异常: {e}")
                results.append((op_name, False))
        
        # 统计结果
        success_count = sum(1 for _, success in results if success)
        print(f"\n操作测试结果: {success_count}/{len(operations)} 个操作触发了dispatch入口")
        
        # 显示成功的操作
        success_ops = [op for op, success in results if success]
        if success_ops:
            print(f"   成功触发的操作: {success_ops}")
        
        return success_count > 0
        
    except Exception as e:
        print(f"\n❌ 操作测试异常: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        torch4ms.disable_globally()

# 主测试函数
def run_all_tests():
    print("🚀 开始运行Dispatch机制入口测试")
    print("=" * 50)
    
    # 运行入口点测试
    test1_passed = test_dispatch_entry_points()
    
    # 运行不同操作测试
    test2_passed = test_different_operations()
    
    print("\n" + "=" * 50)
    print("📋 测试总结")
    print(f"   入口点验证测试: {'✅ 通过' if test1_passed else '❌ 失败'}")
    print(f"   不同操作测试: {'✅ 通过' if test2_passed else '❌ 失败'}")
    
    if test1_passed or test2_passed:
        print("\n🎉 测试成功: 至少有一个测试证明dispatch机制被调用！")
        return True
    else:
        print("\n❌ 测试失败: 所有测试都证明dispatch机制未被调用！")
        print("\n📋 最终结论:")
        print("   PyTorch操作绕过了torch4ms的dispatch机制，直接执行")
        print("   这意味着当前torch4ms环境可能没有正确拦截PyTorch操作")
        return False

if __name__ == "__main__":
    run_all_tests()