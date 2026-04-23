import os
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch
import torch.nn as nn
import torch.optim as optim

import torch4ms
from torch4ms.autograd.ms_autograd_function import extract_and_wrap_loss_fn
from torch4ms.optim import Torch4msOptimizer

# 与 torch4ms 路径一致，便于对比
NUM_EPOCHS = 5
LR = 0.01

def get_dataloaders():
    # 与 test_backward.py 保持一致的数据，方便对比梯度
    x = torch.tensor([[1.0, 2.0, 3.0],
                      [4.0, 5.0, 6.0]], dtype=torch.float32)
    y = torch.tensor([[10.0],
                      [20.0]], dtype=torch.float32)
    # 这里只做一个 batch
    return [(x, y)]

class SimpleNet(nn.Module):
    def __init__(self, in_dim=3, out_dim=1):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.fc(x)

def train_with_torch4ms():
    print("=== 使用 torch4ms + MindSpore 后端训练 ===")
    dataloader = get_dataloaders()
    # 使用原生 PyTorch 损失函数，验证 loss 内部算子拦截转换
    criterion = nn.MSELoss()

    # 在 env 外创建模型和优化器，避免 torch._dynamo 与 torch4ms 冲突
    model = SimpleNet()
    with torch.no_grad():
        model.fc.weight.fill_(0.5)
        model.fc.bias.fill_(0.0)
    optimizer = Torch4msOptimizer(optim.SGD(model.parameters(), lr=LR), model)

    env = torch4ms.default_env()
    with env:
        for epoch in range(NUM_EPOCHS):
            for batch_idx, (inputs, labels) in enumerate(dataloader):
                # 关键：SimpleNet 走 generic_extractor 会出现零梯度，这里直接对底层 Linear 做封装
                loss_wrapper = extract_and_wrap_loss_fn(model.fc, criterion, inputs, labels)
                loss_t4 = loss_wrapper.output
                print(f"[torch4ms] epoch {epoch}, step {batch_idx}, loss = {loss_t4}")

                # 反向传播（在 MindSpore 后端算梯度）
                loss_t4.backward()

                # 把 torch4ms 里的梯度同步回 PyTorch 参数（Torch4msOptimizer.step 也会做一次同步，这里保证 param.grad 已有值）
                from torch4ms.ops import mappings
                param_tensors = loss_wrapper.inputs
                for i, (_, param) in enumerate(model.named_parameters()):
                    if i < len(param_tensors) and param_tensors[i].grad is not None:
                        param.grad = mappings.ms2t(param_tensors[i].grad._elem)
                    else:
                        param.grad = None
                    print(f"  [torch4ms] epoch {epoch}, step {batch_idx}, param {i} grad = {param.grad}")

                optimizer.step()
                optimizer.zero_grad()

        print(f"[torch4ms] 训练完成（Torch4msOptimizer + SGD lr={LR}, epochs={NUM_EPOCHS}），当前权重和偏置：")
        print("  weight:", model.fc.weight.data)
        print("  bias  :", model.fc.bias.data)

def train_with_pytorch():
    print("=== 使用原生 PyTorch 训练 ===")
    dataloader = get_dataloaders()
    model = SimpleNet()
    with torch.no_grad():
        model.fc.weight.fill_(0.5)
        model.fc.bias.fill_(0.0)

    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=LR)

    for epoch in range(NUM_EPOCHS):
        for batch_idx, (inputs, labels) in enumerate(dataloader):
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            print(f"[torch] epoch {epoch}, step {batch_idx}, loss = {loss.item()}")
            loss.backward()
            optimizer.step()

    print(f"[torch] 训练完成（SGD lr={LR}, epochs={NUM_EPOCHS}），当前权重和偏置：")
    print("  weight:", model.fc.weight.data)
    print("  bias  :", model.fc.bias.data)

def main():
    # 模拟你的配置项
    config = {
        "training": {
            "use_torch4ms": True # 改成 False 就会走纯 PyTorch
        }
    }
    use_torch4ms = config.get("training", {}).get("use_torch4ms", False)

    if use_torch4ms:
        train_with_torch4ms()
    else:
        train_with_pytorch()

if __name__ == "__main__":
    main()