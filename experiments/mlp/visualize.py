import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from model.mlp import NeuralODE
from utils.loss import loss_function
import torch
import matplotlib.pyplot as plt

# initialize model and optimizer
model = NeuralODE(input_dim=1, output_dim=1, hidden_dims=[16, 16], activation=torch.nn.Tanh())
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# define initial condition
initial_condition = {
    "x": torch.tensor(2.0, requires_grad=True),
    "y": torch.tensor(0.5, requires_grad=True),
    "dy_dx": torch.tensor(0.2)
}

# train data
x_train = torch.linspace(1, 5, 100, requires_grad=True).unsqueeze(1)

# training loop
for epoch in range(10000):
    optimizer.zero_grad()
    loss = loss_function(model, x_train, initial_condition)
    loss.backward()
    optimizer.step()
    
    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# visualization
# get predictions
x_train_eval = x_train.detach().numpy()  # Convert to numpy for plotting
with torch.no_grad():  # Disable gradient tracking for prediction
    y_pred = model(x_train).detach().numpy()  # Model output

# plot
plt.figure(figsize=(10, 6), dpi = 150)
plt.plot(x_train_eval, y_pred, label='y(x)', color='blue')
plt.scatter([2.0], [0.5], color='red', label='Initial Condition (x=2, y=0.5)', zorder=5)
plt.xlabel('x')
plt.ylabel('y')
plt.xlim(1.0, 5.0)
plt.title('Numerical Solution by Neural Network(MLP)')
plt.legend()
plt.grid(True)
plt.savefig("./experiments/mlp/mlp.png")
plt.show()