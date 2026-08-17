import torchvision
from torch import nn, torch_version
from torch.nn import Sequential
from torch.utils.data import DataLoader

dataset = torchvision.datasets.CIFAR10(root='./dataset', train=False, download=True, transform=torchvision.transforms.ToTensor())

dataloader = DataLoader(dataset, batch_size=1)

class Dfh(nn.Module):
    def __init__(self):
        super(Dfh, self).__init__()
        self.model1 = Sequential(
            nn.Conv2d(3, 32, 5, padding=2),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 5, padding=2),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 5, padding=2),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(1024, 64),
            nn.Linear(64, 10),
        )

    def forward(self, input):
        output = self.model1(input)
        return output

dfh = Dfh()
loss = nn.CrossEntropyLoss()
for data in dataloader:
    imgs, targets = data
    output = dfh(imgs)
    # print(output)
    # print(targets)
    result_loss = loss(output, targets)
    # print(result_loss)
    result_loss.backward()
    print("ok")