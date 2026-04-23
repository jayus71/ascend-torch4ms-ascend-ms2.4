import torch
import torch4ms

env = torch4ms.default_env()
with env:
# 测试torch.randn功能
    print("Testing torch.randn...")
    # 基本测试
    x = torch.randn(2, 3)
    print(f"Basic test - shape: {x.shape}, dtype: {x.dtype}")
    print(f"Values:\n{x}")

    # 测试不同维度
    print("\nTesting different dimensions...")
    x1 = torch.randn(5)
    print(f"1D test - shape: {x1.shape}")

    x2 = torch.randn(2, 4)
    print(f"2D test - shape: {x2.shape}")

    x3 = torch.randn(2, 3, 4)
    print(f"3D test - shape: {x3.shape}")

    # 测试指定数据类型
    print("\nTesting with specified dtype...")
    x_float64 = torch.randn(2, 3, dtype=torch.float64)
    print(f"Float64 test - shape: {x_float64.shape}, dtype: {x_float64.dtype}")

    print("\nAll tests completed successfully!")