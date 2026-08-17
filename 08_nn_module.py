import torch
from debugpy.launcher import output
from torch import nn


class Dfh(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input):
        output = input + 1
        return output

dfh = Dfh()
x = torch.tensor(1.0)
output = dfh(x)
print(output)
