import torch
import torch.nn as nn

# MLP
class SimpleNN(nn.Module):
    def __init__(self, dimensions, xmin, xmax):
        super(SimpleNN, self).__init__()
        self.register_buffer("xmin", torch.tensor(xmin,dtype=torch.float))
        self.register_buffer("xmax", torch.tensor(xmax,dtype=torch.float))
        
        layers = []
        for i in range(len(dimensions) - 1):
            layers.append(nn.Linear(dimensions[i], dimensions[i+1]))
            if i < len(dimensions) - 2:
                layers.append(nn.Tanh())
        self.fc = nn.Sequential(*layers)

        for layer in self.fc:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def normalize_input(self, x):
        return 2 * (x - self.xmin) / (self.xmax - self.xmin) - 1

    def forward(self, x):
        x = self.normalize_input(x)
        return self.fc(x)
