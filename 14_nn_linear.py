import torch
import torchvision
from prometheus_client import delete_from_gateway
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

dataset = torchvision.datasets.CIFAR10(root='./dataset', train=False, download=True, transform=transforms.ToTensor())

dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, drop_last=True)

class Dfh(nn.Module):
    def __init__(self):
        super(Dfh, self).__init__()
        self.linear = nn.Linear(in_features=196608, out_features=10)

    def forward(self, input):
        output = self.linear(input)
        return output

dfh = Dfh()
for data in dataloader:
    imgs, targets = data
    print(imgs.shape)
    output = torch.flatten(imgs)
    print(output.shape)
    output = dfh(output)
    print(output.shape)