import torchvision
import torch
from torch import nn

vgg16 = torchvision.models.vgg16(pretrained=False)

# 保存方式 1 模型结构+模型参数
torch.save(vgg16, "vgg16_method1.pth")

# 保存方式 2 模型参数（官方推荐）
torch.save(vgg16.state_dict(), "vgg16_method2.pth")

# 陷阱
class Dfh(nn.Module):
    def __init__(self):
        super(Dfh, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3)

    def forward(self, x):
        x = self.conv1(x)
        return x

dfh = Dfh()
torch.save(dfh, "dfh_method1.pth")