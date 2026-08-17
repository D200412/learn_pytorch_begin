import torch
from torch import nn

input = torch.tensor([[1, -0.5],
                      [-1, 3]])

print(input.shape)

class Dfh(nn.Module):
    def __init__(self):
        super(Dfh, self).__init__()
        self.relu1 = nn.ReLU()

    def forward(self, input):
        output = self.relu1(input)
        return output

dfh = Dfh()
print(dfh(input))

