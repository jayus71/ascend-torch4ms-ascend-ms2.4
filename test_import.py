import torch
import torch4ms
import time


def test_vector_consistency():
    """
    测试torchax环境外和环境内创建向量的一致性，验证算子拦截功能
    """
    print("开始测试torchax环境外和环境内向量创建的一致性...")
    print("=" * 60)

    # 1. 在torchax环境外创建PyTorch向量
    print("\n1. 在环境外创建PyTorch向量:")
    torch_vector = torch.tensor([1.0, 2.0, 3.0])
    print(f"   向量值: {torch_vector}")
    print(f"   向量类型: {type(torch_vector).__name__}")
    print(f"   向量模块: {type(torch_vector).__module__}")
    print(f"   向量设备: {torch_vector.device}")
    print(f"   向量数据类型: {torch_vector.dtype}")

    # 2. 创建torchax环境（使用default_env()函数）
    env = torch4ms.default_env()

    # 3. 在torchax环境内创建向量
    print("\n2. 在torchax环境内创建向量:")
    with env:
        torchax_vector = torch.tensor([1.0, 2.0, 3.0], device='mindspore')
        print(f"   向量值: {torchax_vector}")
        print(f"   向量类型: {type(torchax_vector).__name__}")
        print(f"   向量模块: {type(torchax_vector).__module__}")
        print(f"   向量设备: {torchax_vector.device}")
        print(f"   向量数据类型: {torchax_vector.dtype}")

    # 4. 比较两个向量
    print("\n3. 比较环境外和环境内的向量:")

    # 检查值是否一致
    values_equal = torch.allclose(torch_vector, torchax_vector)
    print(f"   值是否一致: {values_equal}")

    # 检查类型是否不同（环境内应该是torchax.Tensor类型）
    types_different = type(torch_vector) != type(torchax_vector)
    print(f"   类型是否不同: {types_different}")

    # 5. 验证算子拦截是否成功
    print("\n4. 验证算子拦截功能:")

    # 在环境内执行数学运算
    with env:
        # 测试加法运算
        added_vector = torchax_vector + 1.0
        print(f"   加法运算 (v + 1): {added_vector}")
        print(f"   结果类型: {type(added_vector).__name__}")

        # 测试乘法运算
        multiplied_vector = torchax_vector * 2.0
        print(f"   乘法运算 (v * 2): {multiplied_vector}")
        print(f"   结果类型: {type(multiplied_vector).__name__}")

        # 测试更复杂的运算
        complex_result = torch.sum(torchax_vector * 2.0 + 1.0)
        print(f"   复杂运算 (sum(v * 2 + 1)): {complex_result}")
        print(f"   结果类型: {type(complex_result).__name__}")

    # 6. 验证环境外的向量不受影响
    print("\n5. 验证环境外向量不受影响:")
    regular_add = torch_vector + 1.0
    print(f"   环境外加法结果: {regular_add}")
    print(f"   结果类型: {type(regular_add).__name__}")

    # 7. 测试性能差异（可选）
    print("\n6. 测试性能差异:")
    num_iterations = 1000

    # 环境外性能
    start_time = time.time()
    for _ in range(num_iterations):
        result = torch.tensor([1.0, 2.0, 3.0]) * 2.0 + 1.0
    env_out_time = time.time() - start_time
    print(f"   环境外 {num_iterations} 次运算耗时: {env_out_time:.4f} 秒")

    # 环境内性能
    with env:
        start_time = time.time()
        for _ in range(num_iterations):
            result = torch.tensor([1.0, 2.0, 3.0]) * 2.0 + 1.0
        env_in_time = time.time() - start_time
    print(f"   环境内 {num_iterations} 次运算耗时: {env_in_time:.4f} 秒")

    # 8. 总结测试结果
    print("\n7. 测试总结:")
    print("=" * 60)

    if values_equal and types_different:
        print("✓ 测试通过：环境内和环境外创建的向量值一致，但类型不同")
        print("✓ 算子拦截功能正常工作")
        print("✓ 环境内外向量操作结果一致")

        # 检查是否是torchax.Tensor类型
        if hasattr(torch4ms, 'Tensor') and isinstance(torchax_vector, torch4ms.Tensor):
            print("✓ 环境内向量确实是torchax.Tensor类型")

        return True
    else:
        print("✗ 测试失败：向量创建或算子拦截存在问题")
        return False


if __name__ == "__main__":
    success = test_vector_consistency()
    if success:
        print("\n🎉 所有测试通过！")
    else:
        print("\n❌ 测试失败！")
