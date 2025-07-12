import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model.mlp import NeuralODE
from utils.loss import loss_function
import torch

model = NeuralODE(input_dim=1, output_dim=1, hidden_dims=[64,64], activation=torch.nn.Tanh())
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# define initial condition
initial_condition = {
    "x": torch.tensor(1.0, requires_grad=True),
    "y": torch.tensor(0.5, requires_grad=True),
    "dy_dx": torch.tensor(0.2)
}

# train data
x_train = torch.linspace(1, 5, 100, requires_grad=True).unsqueeze(1)

for epoch in range(10000):
    optimizer.zero_grad()
    loss = loss_function(model, x_train, initial_condition)
    loss.backward()
    optimizer.step()
    
    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")