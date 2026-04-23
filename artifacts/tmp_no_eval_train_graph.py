import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
import mindspore as ms

import torch4ms
from torch4ms.autograd.ms_autograd_function import extract_and_wrap_loss_fn
from torch4ms.ms_config import set_ms_config
from torch4ms.optim import Torch4msOptimizer

set_ms_config(device_target='CPU', device_id=0, mode=ms.GRAPH_MODE)

tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010)),
])
train_set = CIFAR10(root='experiments/resnet_torchax_cifar/data', train=True, download=False, transform=tf)
loader = DataLoader(train_set, batch_size=16, shuffle=True, num_workers=0)
train_batches=[]
for i,b in enumerate(loader):
    train_batches.append(b)
    if i+1>=100:
        break

model = models.resnet18(num_classes=10).to('cpu')
criterion = nn.CrossEntropyLoss()
optimizer = Torch4msOptimizer(optim.SGD(model.parameters(), lr=0.01, momentum=0.9), model)

env = torch4ms.default_env()
model.train()
step = 0
with env:
    for x, y in train_batches:
        step += 1
        loss = extract_and_wrap_loss_fn(model, criterion, x, y).output
        loss.backward(module=model)
        optimizer.step()
        optimizer.zero_grad()
        if step % 10 == 0:
            print(f'[no-eval-train] step={step}, loss={float(loss)}', flush=True)
print('[no-eval-train] PASS_100_STEPS', flush=True)
