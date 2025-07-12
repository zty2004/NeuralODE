import torch.nn as nn
from typing import List, Callable

class NeuralODE(nn.Module):
    """
    MLP structure for solving ODE
    """
    def __init__(self, 
                 input_dim: int = 1, 
                 output_dim: int = 1,
                 hidden_dims: List[int] = [64, 64],
                 activation: Callable = nn.Sigmoid()):
        super().__init__()

        # construct layers
        layers = []
        dims = [input_dim] + hidden_dims + [output_dim]

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            # use activation function
            if i < len(dims) - 2:
                layers.append(activation)

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)