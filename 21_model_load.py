import torch
import torchvision
from httpx import _models
from torch import nn
__import__("20_model_save")

# 方式 1 -> 保存方式 1.加载模型
model = torch.load("vgg16_method1.pth", weights_only=False)
# print(model)

# 方式 2 -> 保存方式 2
vgg16 = torchvision.models.vgg16(pretrained=False)
vgg16.load_state_dict(torch.load("vgg16_method2.pth"))
# model = torch.load("vgg16_method2.pth")
# print(model)
# print(vgg16)

# 陷阱 1

model = torch.load("dfh_method1.pth", weights_only=False)
print(model)