import torch
import torchvision
from functorch.dim import wrap_type
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

dataset = torchvision.datasets.CIFAR10(root="./dataset", train=False, transform=transforms.ToTensor())

dataloader = DataLoader(dataset=dataset, batch_size=64)

class Dfh(nn.Module):
    def __init__(self):
        super(Dfh, self).__init__()
        self.sigmoid = nn.Sigmoid()

    def forward(self, input):
        output = self.sigmoid(input)
        return output

dfh = Dfh()
writer = SummaryWriter("13_sigmoid")
step = 0
for data in dataloader:
    imgs, targets = data
    writer.add_images("input", imgs, step)
    output = dfh(imgs)
    writer.add_images("output", output, step)
    step += 1

writer.close()
