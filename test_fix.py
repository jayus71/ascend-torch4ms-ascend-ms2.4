import torch
import torch4ms

# 打印版本信息
print(f"PyTorch版本: {torch.__version__}")
print(f"torch4ms版本: {torch4ms.__version__}")

# 创建默认环境
env = torch4ms.default_env()
with env:

    # 测试普通张量创建
    print("\n测试1: 创建普通张量")
    try:
        torch4ms_tensor = torch.tensor([1, 2, 3])
        print(f"普通张量: {torch4ms_tensor}")
        print(f"张量类型: {type(torch4ms_tensor)}")
        print(f"张量设备: {torch4ms_tensor.device}")
    except Exception as e:
        print(f"错误: {e}")

    # 测试mindspore设备张量创建
    print("\n测试2: 创建指定mindspore设备的张量")
    try:
        torch4ms_tensor2 = torch.tensor([1, 2, 3], device='mindspore')
        print(f"指定设备的张量: {torch4ms_tensor2}")
        print(f"张量类型: {type(torch4ms_tensor2)}")
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()

    # 测试其他张量创建函数
    print("\n测试3: 创建ones张量")
    try:
        ones_tensor = torch.ones(3, device='mindspore')
        print(f"Ones张量: {ones_tensor}")
        print(f"张量类型: {type(ones_tensor)}")
    except Exception as e:
        print(f"错误: {e}")
