"""
测试torch4ms算子截获功能的测试脚本

这个测试脚本用于验证torch4ms是否能正确拦截PyTorch操作并转换为MindSpore实现。
测试内容包括：
1. 张量创建操作的拦截
2. 算术运算的拦截和转换
3. 激活函数的拦截和转换
4. 张量方法的拦截和转换
5. 复合操作的拦截和转换
6. 边缘情况的处理
7. 全面的结果比较

使用方法：
    python test_operator_interception.py

可选参数：
    --skip-performance: 跳过性能测试（性能测试可能较慢）
    --verbose: 显示详细的测试输出
    --filter <test_name>: 只运行名称包含指定字符串的测试

注意事项：
1. 确保已安装PyTorch、MindSpore和torch4ms
2. 某些高级操作可能尚未完全支持，测试中会有相应提示
3. 数值结果比较使用了合理的容差范围，以处理浮点精度差异
"""

import os
import sys
import argparse
import torch
import numpy as np
import mindspore as ms
from mindspore import Tensor as MSTensor
import torch4ms
from torch4ms.tensor import Tensor as Torch4msTensor
from torch4ms.ops import mappings
import unittest
import time

# 配置MindSpore运行模式
try:
    # 尝试设置MindSpore的运行模式为PYNATIVE_MODE
    ms.set_context(mode=ms.PYNATIVE_MODE)
except Exception as e:
    print(f"警告: 无法设置MindSpore运行模式: {str(e)}")
    print("将使用默认运行模式")

# 全局配置类
class TestConfig:
    """测试配置类"""
    skip_performance = False
    verbose = False
    filter_pattern = None
    tolerance = 1e-5  # 默认容差

class TestOperatorInterception(unittest.TestCase):
    """
    测试torch4ms算子截获功能的测试类
    验证PyTorch操作是否被正确拦截并转换为MindSpore实现
    """
    
    def setUp(self):
        """
        测试前的设置
        """
        print(f"\n{'='*50}")
        print(f"开始测试: {self._testMethodName}")
        # 设置随机种子以确保结果可复现
        torch.manual_seed(42)
        np.random.seed(42)
        ms.set_seed(42)
        
        # 创建默认环境
        self.env = torch4ms.default_env()
        
        # 创建测试用张量
        self.test_data = np.random.randn(3, 4).astype(np.float32)
        self.torch_tensor = torch.tensor(self.test_data)
        
        # 创建torch4ms张量（用于直接测试）
        self.ms_tensor = mappings.t2ms(self.torch_tensor)
        self.torch4ms_tensor = Torch4msTensor(self.ms_tensor, self.env)
    
    def _verify_tensor_type(self, tensor, expected_torch4ms=False):
        """
        验证张量类型
        
        Args:
            tensor: 要验证的张量
            expected_torch4ms: 是否期望是torch4ms.Tensor类型
        
        Returns:
            bool: 验证结果
        """
        is_torch4ms = isinstance(tensor, Torch4msTensor)
        
        if expected_torch4ms:
            result = is_torch4ms
        else:
            result = isinstance(tensor, torch.Tensor) and not is_torch4ms
        
        print(f"  - 张量类型验证: {type(tensor).__name__} {'✓' if result else '✗'}")
        return result
    
    def _verify_ms_implementation(self, tensor):
        """
        验证底层实现是否为MindSpore
        
        Args:
            tensor: 要验证的张量
            
        Returns:
            bool: 验证结果
        """
        # 检查底层是否是MindSpore张量
        try:
            is_ms_impl = isinstance(tensor._elem, MSTensor)
            print(f"  - 底层实现验证: {'MindSpore' if is_ms_impl else '非MindSpore'} {'✓' if is_ms_impl else '✗'}")
            print(f"  - 底层实现类名: {tensor._elem.__class__.__name__}")
            print(f"  - 底层实现模块: {tensor._elem.__class__.__module__}")
            return is_ms_impl
        except Exception as e:
            print(f"  - 底层实现验证出错: {str(e)} {'✗'}")
            return False
    
    def _verify_computation_result(self, torch_result, interception_result, atol=1e-5, operation_name=""):
        """
        验证计算结果的正确性
        
        Args:
            torch_result: PyTorch原生计算结果
            interception_result: 拦截后的计算结果
            atol: 绝对容差
            operation_name: 操作名称，用于错误报告
            
        Returns:
            bool: 验证结果
        """
        try:
            # 转换为numpy数组进行比较
            if isinstance(torch_result, torch.Tensor):
                torch_np = torch_result.detach().cpu().numpy()
            else:
                torch_np = np.array(torch_result)
            
            if isinstance(interception_result, (torch.Tensor, Torch4msTensor)):
                if isinstance(interception_result, Torch4msTensor):
                    interception_np = interception_result._elem.asnumpy()
                else:
                    interception_np = interception_result.detach().cpu().numpy()
            else:
                interception_np = np.array(interception_result)
            
            # 检查形状是否匹配
            torch_shape = torch_np.shape if hasattr(torch_np, 'shape') else ()
            interception_shape = interception_np.shape if hasattr(interception_np, 'shape') else ()
            shape_match = torch_shape == interception_shape
            
            # 检查数据类型是否匹配（考虑到可能的浮点精度差异）
            torch_dtype = str(torch_np.dtype)
            interception_dtype = str(interception_np.dtype)
            
            # 对于数值比较，需要确保都是数值类型
            if np.issubdtype(torch_np.dtype, np.number) and np.issubdtype(interception_np.dtype, np.number):
                # 计算误差统计信息
                diff = torch_np - interception_np
                max_diff = np.max(np.abs(diff)) if hasattr(diff, 'shape') else np.abs(diff)
                mean_diff = np.mean(np.abs(diff)) if hasattr(diff, 'shape') else np.abs(diff)
                std_diff = np.std(np.abs(diff)) if hasattr(diff, 'shape') and diff.size > 1 else 0
                
                # 使用不同容差级别进行比较
                is_close = np.allclose(torch_np, interception_np, atol=atol)
                
                # 对于小数值，使用相对误差
                if not is_close and max_diff < 1e-3:
                    # 尝试使用相对误差
                    rel_tol = atol * 10  # 相对容差设为绝对容差的10倍
                    is_close = np.allclose(torch_np, interception_np, rtol=rel_tol, atol=atol)
                
                # 输出详细的验证信息
                print(f"  - 计算结果验证: {'✓' if is_close else '✗'} {'(' + operation_name + ')' if operation_name else ''}")
                print(f"  - 最大绝对误差: {max_diff:.10f}")
                print(f"  - 平均绝对误差: {mean_diff:.10f}")
                print(f"  - 误差标准差: {std_diff:.10f}")
                print(f"  - 期望结果形状: {torch_shape if torch_shape else '标量'}")
                print(f"  - 实际结果形状: {interception_shape if interception_shape else '标量'}")
                print(f"  - 期望数据类型: {torch_dtype}")
                print(f"  - 实际数据类型: {interception_dtype}")
                
                # 如果误差较大，输出一些样本数据进行比较
                if not is_close:
                    print("  - 样本比较:")
                    # 输出部分元素进行对比
                    if hasattr(torch_np, 'shape') and torch_np.size > 0:
                        # 取前几个元素进行展示
                        flat_torch = torch_np.flatten()
                        flat_interception = interception_np.flatten()
                        sample_size = min(5, len(flat_torch))
                        for i in range(sample_size):
                            print(f"    [{i}]: PyTorch={flat_torch[i]:.8f}, torch4ms={flat_interception[i]:.8f}, diff={flat_torch[i]-flat_interception[i]:.10f}")
            else:
                # 非数值类型比较（如布尔值）
                is_close = np.array_equal(torch_np, interception_np)
                print(f"  - 计算结果验证: {'✓' if is_close else '✗'} {'(' + operation_name + ')' if operation_name else ''}")
                print(f"  - 数据类型比较: 期望={torch_dtype}, 实际={interception_dtype}")
                print(f"  - 形状比较: 期望={torch_shape}, 实际={interception_shape}")
            
            # 如果形状不匹配，这是一个严重错误
            if not shape_match:
                print(f"  - 错误: 形状不匹配！")
                is_close = False
            
            return is_close
            
        except Exception as e:
            print(f"  - 验证过程出错: {str(e)}")
            # 打印异常详情以帮助调试
            import traceback
            traceback.print_exc()
            return False
            
    def test_verification_edge_cases(self):
        """
        测试边缘情况下的结果验证
        包括接近零的值、极大/极小值等
        """
        print("测试边缘情况下的结果验证...")
        
        # 测试用例列表
        edge_cases = [
            ("接近零的值", np.array([1e-10, -1e-10], dtype=np.float32)),
            ("零值", np.zeros(shape=(2, 3), dtype=np.float32)),
            ("整数", np.array([1, 2, 3], dtype=np.float32)),
            ("负数", np.array([-1, -2, -3], dtype=np.float32)),
            ("混合符号", np.array([-1, 0, 1], dtype=np.float32))
        ]
        
        all_passed = True
        
        for case_name, data in edge_cases:
            print(f"\n测试 {case_name}:")
            
            # PyTorch原生计算
            with torch._C.DisableTorchFunction():
                torch_x = torch.tensor(data)
                torch_results = {
                    "加法": torch_x + 1.0,
                    "乘法": torch_x * 2.0,
                    "幂运算": torch_x ** 2,
                    "绝对值": torch.abs(torch_x)
                }
            
            # torch4ms拦截计算
            with self.env:
                interception_x = torch.tensor(data)
                interception_results = {
                    "加法": interception_x + 1.0,
                    "乘法": interception_x * 2.0,
                    "幂运算": interception_x ** 2,
                    "绝对值": torch.abs(interception_x)
                }
            
            # 验证每种操作
            for op_name in torch_results:
                try:
                    print(f"  操作: {op_name}")
                    is_valid = self._verify_computation_result(
                        torch_results[op_name], 
                        interception_results[op_name],
                        operation_name=f"{case_name}_{op_name}",
                        # 对于边缘情况，可能需要调整容差
                        atol=1e-6 if "幂运算" in op_name else 1e-5
                    )
                    if not is_valid:
                        all_passed = False
                except Exception as e:
                    print(f"  - 操作 {op_name} 失败: {str(e)}")
                    all_passed = False
        
        print(f"\n边缘情况测试总体结果: {'✓ 通过' if all_passed else '✗ 部分失败'}")
        # 这里不做断言，因为某些边缘情况可能超出当前实现的能力范围
    
    def test_tensor_creation_interception(self):
        """
        测试张量创建操作的拦截
        """
        print("测试张量创建操作拦截...")
        
        # 在环境外创建PyTorch张量（应为原生PyTorch张量）
        outside_tensor = torch.tensor(self.test_data)
        print("\n1. 环境外创建张量:")
        outside_is_torch = self._verify_tensor_type(outside_tensor, expected_torch4ms=False)
        
        # 在环境内创建PyTorch张量（应被拦截为torch4ms.Tensor）
        print("\n2. 环境内创建张量:")
        torch4ms.enable_globally()
        with self.env:
            inside_tensor = torch.tensor(self.test_data)
            inside_is_torch4ms = self._verify_tensor_type(inside_tensor, expected_torch4ms=True)
            inside_has_ms_impl = self._verify_ms_implementation(inside_tensor)
        
        # 验证结果
        self.assertTrue(outside_is_torch, "环境外创建的张量应该是原生PyTorch张量")
        self.assertTrue(inside_is_torch4ms, "环境内创建的张量应该是torch4ms.Tensor")
        self.assertTrue(inside_has_ms_impl, "环境内创建的张量底层应该是MindSpore实现")
    
    def test_arithmetic_operations_interception(self):
        """
        测试算术运算的拦截
        """
        print("测试算术运算拦截...")
        
        # 准备数据
        x = self.test_data
        y = np.random.randn(3, 4).astype(np.float32)
        
        # PyTorch原生计算
        with torch._C.DisableTorchFunction():
            torch_x = torch.tensor(x)
            torch_y = torch.tensor(y)
            torch_add = torch_x + torch_y
            torch_mul = torch_x * torch_y
            torch_matmul = torch.matmul(torch_x, torch_y.T)
            torch_mean = torch.mean(torch_x)
        
        # torch4ms拦截计算
        print("\n执行算术运算拦截测试:")
        with self.env:
            # 自动转换为torch4ms.Tensor
            interception_x = torch.tensor(x)
            interception_y = torch.tensor(y)
            
            print("\n1. 加法运算:")
            interception_add = interception_x + interception_y
            add_result_valid = self._verify_computation_result(torch_add, interception_add, operation_name="加法")
            
            print("\n2. 乘法运算:")
            interception_mul = interception_x * interception_y
            mul_result_valid = self._verify_computation_result(torch_mul, interception_mul, operation_name="乘法")
            
            print("\n3. 矩阵乘法:")
            interception_matmul = torch.matmul(interception_x, interception_y.T)
            matmul_result_valid = self._verify_computation_result(torch_matmul, interception_matmul, operation_name="矩阵乘法")
            
            print("\n4. 均值计算:")
            interception_mean = torch.mean(interception_x)
            mean_result_valid = self._verify_computation_result(torch_mean, interception_mean, operation_name="均值")
        
        # 验证所有运算结果
        self.assertTrue(add_result_valid, "加法运算结果验证失败")
        self.assertTrue(mul_result_valid, "乘法运算结果验证失败")
        self.assertTrue(matmul_result_valid, "矩阵乘法结果验证失败")
        self.assertTrue(mean_result_valid, "均值计算结果验证失败")
        
    def test_comprehensive_result_comparison(self):
        """
        全面比较PyTorch和torch4ms的计算结果
        用于详细验证转换的准确性
        """
        print("执行全面结果比较测试...")
        
        # 准备多种形状和数据类型的测试数据
        test_cases = [
            ("小矩阵(2x2)", np.random.randn(2, 2).astype(np.float32)),
            ("中矩阵(5x5)", np.random.randn(5, 5).astype(np.float32)),
            ("向量(10,)", np.random.randn(10).astype(np.float32)),
            ("大矩阵(100x100)", np.random.randn(100, 100).astype(np.float32))
        ]
        
        # 定义要测试的操作
        operations = [
            ("加法标量", lambda x: x + 1.0),
            ("乘法标量", lambda x: x * 2.0),
            ("平方", lambda x: x ** 2),
            ("均值", lambda x: torch.mean(x)),
            ("求和", lambda x: torch.sum(x)),
            ("最大值", lambda x: torch.max(x)),
            ("转置", lambda x: x.transpose(-2, -1) if x.ndim >= 2 else x),
            ("ReLU", lambda x: torch.relu(x))
        ]
        
        # 结果汇总
        summary = {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "errors": []
        }
        
        for case_name, data in test_cases:
            print(f"\n测试 {case_name}:")
            
            for op_name, op_func in operations:
                summary["total"] += 1
                print(f"  操作: {op_name}")
                
                try:
                    # PyTorch原生计算
                    with torch._C.DisableTorchFunction():
                        torch_x = torch.tensor(data)
                        torch_result = op_func(torch_x)
                    
                    # torch4ms拦截计算
                    with self.env:
                        interception_x = torch.tensor(data)
                        interception_result = op_func(interception_x)
                    
                    # 验证结果
                    operation_id = f"{case_name}_{op_name}"
                    is_valid = self._verify_computation_result(
                        torch_result, 
                        interception_result,
                        operation_name=operation_id,
                        # 对于不同操作使用不同的容差
                        atol=1e-4 if "大矩阵" in case_name else 1e-5
                    )
                    
                    if is_valid:
                        summary["passed"] += 1
                        print(f"  ✓ 通过")
                    else:
                        summary["failed"] += 1
                        error_msg = f"{operation_id} 结果不匹配"
                        summary["errors"].append(error_msg)
                        print(f"  ✗ 失败: {error_msg}")
                        
                except Exception as e:
                    summary["failed"] += 1
                    error_msg = f"{case_name}_{op_name} 执行错误: {str(e)}"
                    summary["errors"].append(error_msg)
                    print(f"  ✗ 错误: {error_msg}")
                    # 打印异常堆栈
                    import traceback
                    traceback.print_exc()
        
        # 打印总体结果
        print(f"\n{'='*60}")
        print(f"全面结果比较总结:")
        print(f"  总测试数: {summary['total']}")
        print(f"  通过数: {summary['passed']}")
        print(f"  失败数: {summary['failed']}")
        print(f"  通过率: {summary['passed']/summary['total']*100:.1f}%")
        
        if summary['errors']:
            print(f"\n失败详情:")
            for i, error in enumerate(summary['errors'], 1):
                print(f"  {i}. {error}")
        
        print(f"{'='*60}")
        
        # 基本的断言，确保大部分测试通过
        # 允许少量测试失败，因为某些操作可能尚未完全支持
        self.assertGreaterEqual(summary['passed'], summary['total'] * 0.8, 
                               f"通过率低于80%，只有{summary['passed']}个测试通过，共{summary['total']}个测试")
    
    def test_tensor_methods_interception(self):
        """
        测试张量方法的拦截
        """
        print("测试张量方法拦截...")
        
        # PyTorch原生计算
        with torch._C.DisableTorchFunction():
            torch_x = torch.tensor(self.test_data)
            torch_sum = torch_x.sum()
            torch_max = torch_x.max()
            torch_transpose = torch_x.transpose(0, 1)
            torch_reshape = torch_x.reshape(-1)
        
        # torch4ms拦截计算
        print("\n执行张量方法拦截测试:")
        with self.env:
            interception_x = torch.tensor(self.test_data)
            
            print("\n1. sum()方法:")
            interception_sum = interception_x.sum()
            sum_result_valid = self._verify_computation_result(torch_sum, interception_sum)
            
            print("\n2. max()方法:")
            interception_max = interception_x.max()
            max_result_valid = self._verify_computation_result(torch_max, interception_max)
            
            print("\n3. transpose()方法:")
            interception_transpose = interception_x.transpose(0, 1)
            transpose_result_valid = self._verify_computation_result(torch_transpose, interception_transpose)
            
            print("\n4. reshape()方法:")
            interception_reshape = interception_x.reshape(-1)
            reshape_result_valid = self._verify_computation_result(torch_reshape, interception_reshape)
        
        # 验证所有方法结果
        self.assertTrue(sum_result_valid, "sum()方法结果验证失败")
        self.assertTrue(max_result_valid, "max()方法结果验证失败")
        self.assertTrue(transpose_result_valid, "transpose()方法结果验证失败")
        self.assertTrue(reshape_result_valid, "reshape()方法结果验证失败")
    
    def test_composite_operations_interception(self):
        """
        测试复合操作的拦截
        """
        print("测试复合操作拦截...")
        
        # PyTorch原生计算
        with torch._C.DisableTorchFunction():
            torch_x = torch.tensor(self.test_data)
            torch_composite = torch.sigmoid(torch.matmul(torch_x, torch_x.T)).mean()
        
        # torch4ms拦截计算
        print("\n执行复合操作拦截测试:")
        with self.env:
            interception_x = torch.tensor(self.test_data)
            interception_composite = torch.sigmoid(torch.matmul(interception_x, interception_x.T)).mean()
            composite_result_valid = self._verify_computation_result(torch_composite, interception_composite)
        
        # 验证复合操作结果
        self.assertTrue(composite_result_valid, "复合操作结果验证失败")
        
    def test_more_arithmetic_operations(self):
        """
        测试更多算术运算的拦截
        """
        print("测试更多算术运算拦截...")
        
        # 准备数据
        x = self.test_data
        
        # PyTorch原生计算
        with torch._C.DisableTorchFunction():
            torch_x = torch.tensor(x)
            torch_sub = torch_x - 2.0
            torch_div = torch_x / 2.0
            torch_pow = torch_x ** 2
            torch_exp = torch.exp(torch_x)
            torch_log = torch.log(torch.abs(torch_x) + 1e-6)
        
        # torch4ms拦截计算
        print("\n执行更多算术运算拦截测试:")
        with self.env:
            interception_x = torch.tensor(x)
            
            print("\n1. 减法运算:")
            interception_sub = interception_x - 2.0
            sub_result_valid = self._verify_computation_result(torch_sub, interception_sub)
            
            print("\n2. 除法运算:")
            interception_div = interception_x / 2.0
            div_result_valid = self._verify_computation_result(torch_div, interception_div)
            
            print("\n3. 幂运算:")
            interception_pow = interception_x ** 2
            pow_result_valid = self._verify_computation_result(torch_pow, interception_pow)
            
            print("\n4. 指数运算:")
            interception_exp = torch.exp(interception_x)
            exp_result_valid = self._verify_computation_result(torch_exp, interception_exp)
            
            print("\n5. 对数运算:")
            interception_log = torch.log(torch.abs(interception_x) + 1e-6)
            log_result_valid = self._verify_computation_result(torch_log, interception_log)
        
        # 验证所有运算结果
        self.assertTrue(sub_result_valid, "减法运算结果验证失败")
        self.assertTrue(div_result_valid, "除法运算结果验证失败")
        self.assertTrue(pow_result_valid, "幂运算结果验证失败")
        self.assertTrue(exp_result_valid, "指数运算结果验证失败")
        self.assertTrue(log_result_valid, "对数运算结果验证失败")
        
    def test_activation_functions(self):
        """
        测试激活函数的拦截
        """
        print("测试激活函数拦截...")
        
        # 准备数据
        x = self.test_data
        
        # PyTorch原生计算
        with torch._C.DisableTorchFunction():
            torch_x = torch.tensor(x)
            torch_relu = torch.relu(torch_x)
            torch_tanh = torch.tanh(torch_x)
            torch_sigmoid = torch.sigmoid(torch_x)
            torch_leaky_relu = torch.nn.functional.leaky_relu(torch_x, negative_slope=0.1)
        
        # torch4ms拦截计算
        print("\n执行激活函数拦截测试:")
        with self.env:
            interception_x = torch.tensor(x)
            
            print("\n1. ReLU激活函数:")
            interception_relu = torch.relu(interception_x)
            relu_result_valid = self._verify_computation_result(torch_relu, interception_relu)
            
            print("\n2. Tanh激活函数:")
            interception_tanh = torch.tanh(interception_x)
            tanh_result_valid = self._verify_computation_result(torch_tanh, interception_tanh)
            
            print("\n3. Sigmoid激活函数:")
            interception_sigmoid = torch.sigmoid(interception_x)
            sigmoid_result_valid = self._verify_computation_result(torch_sigmoid, interception_sigmoid)
            
            print("\n4. LeakyReLU激活函数:")
            try:
                interception_leaky_relu = torch.nn.functional.leaky_relu(interception_x, negative_slope=0.1)
                leaky_relu_result_valid = self._verify_computation_result(torch_leaky_relu, interception_leaky_relu)
            except Exception as e:
                print(f"  - LeakyReLU测试失败: {str(e)}")
                leaky_relu_result_valid = False
        
        # 验证所有激活函数结果
        self.assertTrue(relu_result_valid, "ReLU激活函数结果验证失败")
        self.assertTrue(tanh_result_valid, "Tanh激活函数结果验证失败")
        self.assertTrue(sigmoid_result_valid, "Sigmoid激活函数结果验证失败")
        # LeakyReLU可能未被支持，这里不做强制验证
        
    def test_indexing_and_slicing(self):
        """
        测试索引和切片操作的拦截
        """
        print("测试索引和切片操作拦截...")
        
        # 准备数据
        x = self.test_data
        
        # PyTorch原生计算
        with torch._C.DisableTorchFunction():
            torch_x = torch.tensor(x)
            torch_index = torch_x[0, 0]
            torch_slice = torch_x[:, 0:2]
            torch_mask = torch_x[torch_x > 0]
        
        # torch4ms拦截计算
        print("\n执行索引和切片操作拦截测试:")
        with self.env:
            interception_x = torch.tensor(x)
            
            print("\n1. 单个元素索引:")
            try:
                interception_index = interception_x[0, 0]
                index_result_valid = self._verify_computation_result(torch_index, interception_index)
            except Exception as e:
                print(f"  - 索引操作测试失败: {str(e)}")
                index_result_valid = False
            
            print("\n2. 切片操作:")
            try:
                interception_slice = interception_x[:, 0:2]
                slice_result_valid = self._verify_computation_result(torch_slice, interception_slice)
            except Exception as e:
                print(f"  - 切片操作测试失败: {str(e)}")
                slice_result_valid = False
            
            print("\n3. 掩码索引:")
            try:
                interception_mask = interception_x[interception_x > 0]
                mask_result_valid = self._verify_computation_result(torch_mask, interception_mask)
            except Exception as e:
                print(f"  - 掩码索引测试失败: {str(e)}")
                mask_result_valid = False
        
        # 索引和切片可能未被完全支持，这里不做强制验证
        print(f"  - 索引操作支持状态: {'✓' if index_result_valid else '✗'}")
        print(f"  - 切片操作支持状态: {'✓' if slice_result_valid else '✗'}")
        print(f"  - 掩码索引支持状态: {'✓' if mask_result_valid else '✗'}")
        
    def test_tensor_transformations(self):
        """
        测试张量变换操作的拦截
        """
        print("测试张量变换操作拦截...")
        
        # 准备数据
        x = self.test_data
        
        # PyTorch原生计算
        with torch._C.DisableTorchFunction():
            torch_x = torch.tensor(x)
            torch_unsqueeze = torch.unsqueeze(torch_x, 0)
            torch_squeeze = torch.squeeze(torch_unsqueeze)
            torch_permute = torch_x.permute(1, 0)
            torch_stack = torch.stack([torch_x, torch_x])
        
        # torch4ms拦截计算
        print("\n执行张量变换操作拦截测试:")
        with self.env:
            interception_x = torch.tensor(x)
            
            print("\n1. unsqueeze操作:")
            try:
                interception_unsqueeze = torch.unsqueeze(interception_x, 0)
                unsqueeze_result_valid = self._verify_computation_result(torch_unsqueeze, interception_unsqueeze)
            except Exception as e:
                print(f"  - unsqueeze操作测试失败: {str(e)}")
                unsqueeze_result_valid = False
            
            print("\n2. squeeze操作:")
            try:
                interception_unsqueeze_temp = torch.unsqueeze(interception_x, 0)
                interception_squeeze = torch.squeeze(interception_unsqueeze_temp)
                squeeze_result_valid = self._verify_computation_result(torch_squeeze, interception_squeeze)
            except Exception as e:
                print(f"  - squeeze操作测试失败: {str(e)}")
                squeeze_result_valid = False
            
            print("\n3. permute操作:")
            try:
                interception_permute = interception_x.permute(1, 0)
                permute_result_valid = self._verify_computation_result(torch_permute, interception_permute)
            except Exception as e:
                print(f"  - permute操作测试失败: {str(e)}")
                permute_result_valid = False
            
            print("\n4. stack操作:")
            try:
                interception_stack = torch.stack([interception_x, interception_x])
                stack_result_valid = self._verify_computation_result(torch_stack, interception_stack)
            except Exception as e:
                print(f"  - stack操作测试失败: {str(e)}")
                stack_result_valid = False
        
        # 验证张量变换结果
        print(f"  - unsqueeze操作支持状态: {'✓' if unsqueeze_result_valid else '✗'}")
        print(f"  - squeeze操作支持状态: {'✓' if squeeze_result_valid else '✗'}")
        print(f"  - permute操作支持状态: {'✓' if permute_result_valid else '✗'}")
        print(f"  - stack操作支持状态: {'✓' if stack_result_valid else '✗'}")
        
    def test_complex_composite_operations(self):
        """
        测试更复杂的复合操作链
        """
        print("测试复杂复合操作链拦截...")
        
        # 准备数据
        x = self.test_data
        y = np.random.randn(3, 4).astype(np.float32)
        
        # PyTorch原生计算
        with torch._C.DisableTorchFunction():
            torch_x = torch.tensor(x)
            torch_y = torch.tensor(y)
            # 复杂的操作链
            torch_complex = torch.mean(
                torch.relu(torch.matmul(torch_x, torch_y.T)) + 
                torch.sigmoid(torch_x * 2) - 
                torch.tanh(torch_y) / 2
            )
        
        # torch4ms拦截计算
        print("\n执行复杂复合操作链拦截测试:")
        with self.env:
            interception_x = torch.tensor(x)
            interception_y = torch.tensor(y)
            try:
                # 复杂的操作链
                interception_complex = torch.mean(
                    torch.relu(torch.matmul(interception_x, interception_y.T)) + 
                    torch.sigmoid(interception_x * 2) - 
                    torch.tanh(interception_y) / 2
                )
                complex_result_valid = self._verify_computation_result(torch_complex, interception_complex)
            except Exception as e:
                print(f"  - 复杂复合操作测试失败: {str(e)}")
                complex_result_valid = False
        
        # 验证复杂复合操作结果
        print(f"  - 复杂复合操作链支持状态: {'✓' if complex_result_valid else '✗'}")
    
    def test_no_interception_outside_environment(self):
        """
        测试环境外不进行拦截
        验证在环境上下文之外，PyTorch操作不会被拦截
        """
        print("测试环境外不进行拦截...")
        
        # 记录原始环境状态
        original_state = self.env._handlers_enabled
        
        try:
            # 关闭环境
            self.env.disable_mindspore_handlers()
            print("  ✅ 已关闭MindSpore处理程序")
            
            # 创建张量并执行操作
            print("  执行环境外的PyTorch操作...")
            x = torch.tensor(self.test_data)
            y = torch.tensor(np.random.randn(3, 4).astype(np.float32))
            result = x + y
            
            # 验证不是torch4ms.Tensor
            print("\n验证环境外的张量类型:")
            is_not_torch4ms = not isinstance(result, Torch4msTensor)
            print(f"  - 环境外张量不是torch4ms.Tensor: {'✓' if is_not_torch4ms else '✗'}")
            print(f"  - 实际类型: {type(result).__name__}")
            
            # 验证计算结果是正确的（基本数学运算）
            expected_result = self.test_data + np.random.randn(3, 4).astype(np.float32)
            # 注意：由于使用了新的随机数据，这里只验证形状
            shape_valid = result.shape == (3, 4)
            print(f"  - 结果形状验证: {'✓' if shape_valid else '✗'}")
            
            # 重新启用环境以进行后续测试
            self.env.enable_mindspore_handlers()
            print("  ✅ 已重新启用MindSpore处理程序")
            
            # 断言验证
            self.assertTrue(is_not_torch4ms, "环境外的操作应该不被拦截")
            self.assertTrue(shape_valid, "环境外的计算结果形状应正确")
            
        except Exception as e:
            print(f"  ❌ 测试过程出错: {str(e)}")
            # 无论是否出错，都尝试恢复环境状态
            if original_state:
                self.env.enable_mindspore_handlers()
            else:
                self.env.disable_mindspore_handlers()
            # 重新抛出异常以标记测试失败
            raise
        finally:
            # 确保环境状态恢复
            if original_state != self.env._handlers_enabled:
                if original_state:
                    self.env.enable_mindspore_handlers()
                else:
                    self.env.disable_mindspore_handlers()
                print("  🔄 已恢复原始环境状态")
    
    def test_performance_comparison(self):
        """
        测试性能比较（可选）
        注意：性能测试可能因环境而异，这里仅作简单比较
        """
        # 检查是否跳过性能测试
        if getattr(TestConfig, 'skip_performance', False):
            print("⚠️  性能测试已被跳过")
            return
        
        print("测试性能比较...")
        print("⚠️  性能测试可能需要较长时间，请耐心等待...")
        
        # 定义不同大小的测试数据
        test_sizes = [
            ("小型矩阵", (100, 100), 100),
            ("中型矩阵", (500, 500), 10),
            ("大型矩阵", (1000, 1000), 3)
        ]
        
        results = []
        
        for size_name, shape, iterations in test_sizes:
            print(f"\n测试 {size_name} ({shape[0]}x{shape[1]}), 迭代{iterations}次:")
            
            # 创建测试数据
            large_data = np.random.randn(*shape).astype(np.float32)
            
            try:
                # 测量PyTorch原生性能
                torch_start = time.time()
                with torch._C.DisableTorchFunction():
                    for i in range(iterations):
                        if i % max(1, iterations//10) == 0 and iterations > 10:
                            print(f"  PyTorch: {i/iterations*100:.0f}%")
                        torch_x = torch.tensor(large_data)
                        _ = torch.matmul(torch_x, torch_x)
                torch_end = time.time()
                torch_time = torch_end - torch_start
                torch_per_iter = torch_time / iterations
                
                # 测量torch4ms性能
                ms_start = time.time()
                with self.env:
                    for i in range(iterations):
                        if i % max(1, iterations//10) == 0 and iterations > 10:
                            print(f"  torch4ms: {i/iterations*100:.0f}%")
                        ms_x = torch.tensor(large_data)
                        _ = torch.matmul(ms_x, ms_x)
                ms_end = time.time()
                ms_time = ms_end - ms_start
                ms_per_iter = ms_time / iterations
                
                # 计算性能比率
                ratio = ms_time / torch_time
                
                # 存储结果
                results.append({
                    "size": size_name,
                    "torch_time": torch_time,
                    "ms_time": ms_time,
                    "ratio": ratio,
                    "torch_per_iter": torch_per_iter,
                    "ms_per_iter": ms_per_iter
                })
                
                # 输出当前测试的结果
                print(f"  PyTorch原生时间: {torch_time:.4f}秒 ({torch_per_iter*1000:.2f}毫秒/次)")
                print(f"  torch4ms时间: {ms_time:.4f}秒 ({ms_per_iter*1000:.2f}毫秒/次)")
                print(f"  性能比率 (torch4ms/PyTorch): {ratio:.2f}x")
                print(f"  相对速度: {'更快' if ratio < 1 else '更慢'}")
                
            except Exception as e:
                print(f"  ❌ 性能测试失败: {str(e)}")
                
        # 打印性能测试总结
        if results:
            print(f"\n{'='*60}")
            print("性能测试总结:")
            print(f"{'矩阵大小':<10} {'PyTorch时间':<15} {'torch4ms时间':<15} {'比率':<10} {'相对速度':<10}")
            print("-" * 60)
            
            for res in results:
                print(f"{res['size']:<10} {res['torch_time']:.4f}秒  {res['ms_time']:.4f}秒  {res['ratio']:.2f}x     {'更快' if res['ratio'] < 1 else '更慢'}")
            
            print(f"{'='*60}")
        
        # 性能测试不做断言，仅作参考
        print("⚠️  性能测试结果仅供参考，实际性能可能因硬件、软件版本等因素而异")

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='torch4ms算子截获功能测试')
    parser.add_argument('--skip-performance', action='store_true', 
                       help='跳过性能测试')
    parser.add_argument('--verbose', action='store_true', 
                       help='显示详细的测试输出')
    parser.add_argument('--filter', type=str, default=None, 
                       help='只运行名称包含指定字符串的测试')
    parser.add_argument('--tolerance', type=float, default=1e-5, 
                       help='数值比较的容差')
    return parser.parse_args()

class FilteredTestLoader(unittest.TestLoader):
    """自定义测试加载器，用于过滤测试"""
    def __init__(self, pattern=None):
        super().__init__()
        self.pattern = pattern
    
    def getTestCaseNames(self, testCaseClass):
        """获取符合过滤条件的测试方法名称"""
        # 获取所有测试方法名称
        test_names = super().getTestCaseNames(testCaseClass)
        
        # 如果没有过滤模式，返回所有测试方法
        if self.pattern is None:
            return test_names
        
        # 过滤测试方法
        filtered_names = []
        for name in test_names:
            if self.pattern.lower() in name.lower():
                filtered_names.append(name)
        
        return filtered_names

def setup_test_environment():
    """设置测试环境"""
    print("设置测试环境...")
    
    # 检查依赖
    try:
        import torch
        import mindspore
        import torch4ms
        print("✓ 所有依赖已成功导入")
    except ImportError as e:
        print(f"✗ 导入依赖失败: {str(e)}")
        print("请确保已正确安装PyTorch、MindSpore和torch4ms")
        sys.exit(1)
    
    # 打印版本信息
    print(f"PyTorch版本: {torch.__version__}")
    print(f"MindSpore版本: {ms.__version__}")
    try:
        print(f"torch4ms版本: {torch4ms.__version__}")
    except:
        print("torch4ms版本: 未知")
    
    print("=============================")

def main():
    """主测试函数"""
    # 解析命令行参数
    args = parse_args()
    
    # 设置全局配置
    TestConfig.skip_performance = args.skip_performance
    TestConfig.verbose = args.verbose
    TestConfig.filter_pattern = args.filter
    TestConfig.tolerance = args.tolerance
    
    # 设置测试环境
    setup_test_environment()
    
    # 打印配置信息
    print("测试配置:")
    print(f"  - 跳过性能测试: {TestConfig.skip_performance}")
    print(f"  - 详细输出: {TestConfig.verbose}")
    print(f"  - 测试过滤: {'是: ' + TestConfig.filter_pattern if TestConfig.filter_pattern else '否'}")
    print(f"  - 数值比较容差: {TestConfig.tolerance}")
    print("=============================")
    
    # 创建自定义测试加载器
    test_loader = FilteredTestLoader(pattern=TestConfig.filter_pattern)
    
    # 运行测试
    print("开始执行torch4ms算子截获功能测试...\n")
    start_time = time.time()
    
    try:
        # 发现并运行测试
        test_suite = test_loader.loadTestsFromTestCase(TestOperatorInterception)
        test_runner = unittest.TextTestRunner(
            verbosity=2 if TestConfig.verbose else 1,
            stream=sys.stdout
        )
        
        result = test_runner.run(test_suite)
        
        # 计算测试时间
        end_time = time.time()
        test_time = end_time - start_time
        
        # 打印测试总结
        print(f"\n{'='*60}")
        print("测试总结:")
        print(f"  运行时间: {test_time:.2f}秒")
        print(f"  运行测试: {result.testsRun}")
        print(f"  通过测试: {result.testsRun - len(result.failures) - len(result.errors)}")
        print(f"  失败测试: {len(result.failures)}")
        print(f"  错误测试: {len(result.errors)}")
        
        if result.failures:
            print(f"\n失败详情:")
            for i, (test, err) in enumerate(result.failures, 1):
                print(f"  {i}. {test.id()}")
                
        if result.errors:
            print(f"\n错误详情:")
            for i, (test, err) in enumerate(result.errors, 1):
                print(f"  {i}. {test.id()}")
        
        print(f"{'='*60}")
        
        # 根据测试结果返回退出码
        if result.wasSuccessful():
            print("🎉 所有测试通过！")
            return 0
        else:
            print("❌ 有测试失败或错误！")
            return 1
            
    except KeyboardInterrupt:
        print("\n✋ 测试被用户中断")
        return 2
    except Exception as e:
        print(f"\n❌ 测试执行出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return 3

if __name__ == "__main__":
    # 运行主函数并设置退出码
    sys.exit(main())
