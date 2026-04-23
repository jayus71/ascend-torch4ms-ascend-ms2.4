import torch
import sys
import os

# 添加项目根目录到路径
sys.path.append(os.path.abspath('.'))

import torch4ms

def test_conv1d():
    """测试conv1d功能"""
    print("Testing conv1d...")
    # 创建输入张量 [batch_size, in_channels, length]
    input = torch.randn(2, 3, 10)
    # 创建权重张量 [out_channels, in_channels/groups, kernel_size]
    weight = torch.randn(4, 3, 3)
    # 创建偏置张量 [out_channels]
    bias = torch.randn(4)
    
    # 测试conv1d
    try:
        output = torch.nn.functional.conv1d(
            input, weight, bias, 
            stride=(1,), padding=(1,), dilation=(1,), groups=1
        )
        print(f"conv1d output shape: {output.shape}")
        print("conv1d test passed!")
    except Exception as e:
        print(f"conv1d test failed: {e}")
        return False
    return True

def test_conv2d():
    """测试conv2d功能"""
    print("\nTesting conv2d...")
    # 创建输入张量 [batch_size, in_channels, height, width]
    input = torch.randn(2, 3, 10, 10)
    # 创建权重张量 [out_channels, in_channels/groups, kernel_height, kernel_width]
    weight = torch.randn(4, 3, 3, 3)
    # 创建偏置张量 [out_channels]
    bias = torch.randn(4)
    
    # 测试conv2d
    try:
        output = torch.nn.functional.conv2d(
            input, weight, bias, 
            stride=(1, 1), padding=(1, 1), dilation=(1, 1), groups=1
        )
        print(f"conv2d output shape: {output.shape}")
        print("conv2d test passed!")
    except Exception as e:
        print(f"conv2d test failed: {e}")
        return False
    return True

def test_conv3d():
    """测试conv3d功能"""
    print("\nTesting conv3d...")
    # 创建输入张量 [batch_size, in_channels, depth, height, width]
    input = torch.randn(2, 3, 10, 10, 10)
    # 创建权重张量 [out_channels, in_channels/groups, kernel_depth, kernel_height, kernel_width]
    weight = torch.randn(4, 3, 3, 3, 3)
    # 创建偏置张量 [out_channels]
    bias = torch.randn(4)
    
    # 测试conv3d
    try:
        output = torch.nn.functional.conv3d(
            input, weight, bias, 
            stride=(1, 1, 1), padding=(1, 1, 1), dilation=(1, 1, 1), groups=1
        )
        print(f"conv3d output shape: {output.shape}")
        print("conv3d test passed!")
    except Exception as e:
        print(f"conv3d test failed: {e}")
        return False
    return True

if __name__ == "__main__":
    print("Testing convolution functions in torch4ms...")
    print("=" * 50)
    
    # 运行所有测试
    env = torch4ms.default_env()
    with env:
        test_results = []
        test_results.append(test_conv1d())
        test_results.append(test_conv2d())
        test_results.append(test_conv3d())

    print("\n" + "=" * 50)
    print("Test Summary:")
    print(f"Total tests: {len(test_results)}")
    print(f"Passed: {sum(test_results)}")
    print(f"Failed: {len(test_results) - sum(test_results)}")
    
    if all(test_results):
        print("All tests passed!")
    else:
        print("Some tests failed!")
        sys.exit(1)