import torch
import numpy as np
import mindspore as ms
import torch4ms
from torch4ms.tensor import Tensor as Torch4msTensor
from torch4ms.ops import mappings

# 设置随机种子以确保结果可复现
torch.manual_seed(42)
np.random.seed(42)
ms.set_seed(42)

# 配置MindSpore运行模式
try:
    ms.set_context(mode=ms.PYNATIVE_MODE)
except Exception as e:
    print(f"警告: 无法设置MindSpore运行模式: {str(e)}")

def test_argmax_interception():
    """
    测试torch.argmax算子的拦截是否成功
    """
    print("\n测试torch.argmax算子拦截")
    print("="*50)
    
    # 创建测试数据
    np_data = np.random.randn(2, 3, 4).astype(np.float32)
    ms_tensor = torch.tensor(np_data, device='mindspore')
    torch_tensor = torch.tensor(np_data)
    
    print(f"\n原始数据形状: {torch_tensor.shape}")
    print(f"原始数据类型: {type(torch_tensor).__name__}")
    print(f"是否为torch4ms.Tensor: {isinstance(ms_tensor, Torch4msTensor)}")
    
    # 如果是torch4ms.Tensor，显示底层实现
    if isinstance(ms_tensor, Torch4msTensor):
        print(f"底层实现类型: {type(ms_tensor._elem).__name__}")
        print(f"底层实现模块: {ms_tensor._elem.__class__.__module__}")
    
    # 测试1: 默认维度下的argmax（返回全局最大值索引）
    print("\n测试1: 默认维度下的argmax")
    result = torch.argmax(torch_tensor)
    print(f"计算结果: {result}")
    print(f"结果类型: {type(result).__name__}")
    
    # 测试2: 指定维度的argmax（dim=2）
    print("\n测试2: 指定维度的argmax (dim=2)")
    result_dim = torch.argmax(torch_tensor, dim=2)
    print(f"计算结果形状: {result_dim.shape}")
    print(f"计算结果: {result_dim}")
    print(f"结果类型: {type(result_dim).__name__}")
    
    # 测试3: 保持维度的argmax
    print("\n测试3: 保持维度的argmax (dim=1, keepdim=True)")
    result_keepdim = torch.argmax(torch_tensor, dim=1, keepdim=True)
    print(f"计算结果形状: {result_keepdim.shape}")
    print(f"计算结果: {result_keepdim}")
    print(f"结果类型: {type(result_keepdim).__name__}")
    
    # 验证结果正确性
    print("\n验证结果正确性:")
    # 使用numpy计算参考结果
    np_argmax = np.argmax(np_data)
    np_argmax_dim = np.argmax(np_data, axis=2)
    np_argmax_keepdim = np.argmax(np_data, axis=1, keepdims=True)
    
    # 转换torch4ms结果为numpy
    def to_numpy(tensor):
        if isinstance(tensor, Torch4msTensor):
            return tensor._elem.asnumpy()
        elif isinstance(tensor, torch.Tensor):
            return tensor.detach().cpu().numpy()
        else:
            return np.array(tensor)
    
    torch4ms_argmax = to_numpy(result)
    torch4ms_argmax_dim = to_numpy(result_dim)
    torch4ms_argmax_keepdim = to_numpy(result_keepdim)
    
    print(f"numpy argmax (默认维度): {np_argmax}")
    print(f"torch4ms argmax (默认维度): {torch4ms_argmax}")
    print(f"结果一致: {np.array_equal(np_argmax, torch4ms_argmax)}")
    
    print(f"numpy argmax (dim=2): {np_argmax_dim}")
    print(f"torch4ms argmax (dim=2): {torch4ms_argmax_dim}")
    print(f"结果一致: {np.array_equal(np_argmax_dim, torch4ms_argmax_dim)}")
    
    print(f"numpy argmax (dim=1, keepdim=True) 形状: {np_argmax_keepdim.shape}")
    print(f"torch4ms argmax (dim=1, keepdim=True) 形状: {torch4ms_argmax_keepdim.shape}")
    print(f"结果一致: {np.array_equal(np_argmax_keepdim, torch4ms_argmax_keepdim)}")

def test_related_ops_interception():
    """
    测试与argmax相关的其他算子拦截
    """
    print("\n\n测试相关算子拦截")
    print("="*50)
    
    # 创建测试数据
    np_data = np.random.randn(2, 3, 4).astype(np.float32)
    torch_tensor = torch.tensor(np_data, device='mindspore')
    
    # 测试argmin
    print("\n测试torch.argmin算子")
    result_argmin = torch.argmin(torch_tensor, dim=1)
    print(f"计算结果形状: {result_argmin.shape}")
    print(f"计算结果: {result_argmin}")
    print(f"结果类型: {type(result_argmin).__name__}")
    
    # 验证与numpy结果一致性
    np_argmin = np.argmin(np_data, axis=1)
    torch4ms_argmin = to_numpy(result_argmin)
    print(f"numpy argmin: {np_argmin}")
    print(f"torch4ms argmin: {torch4ms_argmin}")
    print(f"结果一致: {np.array_equal(np_argmin, torch4ms_argmin)}")
    
    # 测试max（带索引）
    print("\n测试torch.max算子（带dim参数）")
    result_max_values, result_max_indices = torch.max(torch_tensor, dim=2)
    print(f"最大值形状: {result_max_values.shape}")
    print(f"最大值索引形状: {result_max_indices.shape}")
    print(f"最大值类型: {type(result_max_values).__name__}")
    print(f"最大值索引类型: {type(result_max_indices).__name__}")
    
    # 验证与numpy结果一致性
    np_max_values = np.max(np_data, axis=2)
    np_max_indices = np.argmax(np_data, axis=2)
    torch4ms_max_values = to_numpy(result_max_values)
    torch4ms_max_indices = to_numpy(result_max_indices)
    print(f"numpy max值: {np_max_values}")
    print(f"torch4ms max值: {torch4ms_max_values}")
    print(f"max值一致: {np.allclose(np_max_values, torch4ms_max_values)}")
    print(f"max索引一致: {np.array_equal(np_max_indices, torch4ms_max_indices)}")

# 辅助函数：转换为numpy
def to_numpy(tensor):
    if isinstance(tensor, Torch4msTensor):
        return tensor._elem.asnumpy()
    elif isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    else:
        return np.array(tensor)

if __name__ == "__main__":
    # 运行argmax测试
    test_argmax_interception()
    
    # 运行相关算子测试
    test_related_ops_interception()
    
    print("\n\n所有测试完成！")
