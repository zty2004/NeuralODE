import sys
import os
import torch
import matplotlib.pyplot as plt
import argparse
import numpy as np
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from model.mlp import NeuralODE
from utils.loss import loss_function

def solve_mlp(x0, y0, y0_prime, x_forward_end=5.0, x_backward_end=1.0, plot=False, stability=False):
    # initialize model and optimizer
    model = NeuralODE(input_dim=1, output_dim=1, hidden_dims=[16, 16], activation=torch.nn.SiLU())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # define initial condition
    initial_condition = {
        "x": torch.tensor(x0, requires_grad=True),
        "y": torch.tensor(y0, requires_grad=True),
        "dy_dx": torch.tensor(y0_prime)
    }

    # train data
    x_train = torch.linspace(x_backward_end, x_forward_end, 100, requires_grad=True).unsqueeze(1)

    # training loop
    while True:
        optimizer.zero_grad()
        loss = loss_function(model, x_train, initial_condition)
        loss.backward()
        optimizer.step()

        print(f"Loss is {loss}")

        if loss < 0.001 * y0:
            break
        
        # if epoch % 1000 == 0:
        #     print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

    # visualization
    # get predictions
    x_eval = x_train.detach().numpy()  # Convert to numpy for plotting
    with torch.no_grad(): # Disable gradient tracking for prediction
        y_pred = model(x_train).detach().numpy() # Model output

    if plot:
        plt.figure(figsize=(10, 6), dpi=150)
        plt.plot(x_eval, y_pred, label='y(x)', color='blue')
        plt.scatter([x0], [y0], color='red', 
                   label=f'Initial Condition (x={x0}, y={y0}, y\'={y0_prime})', zorder=5)
        plt.xlabel('x')
        plt.ylabel('y')
        plt.xlim(x_backward_end, x_forward_end)
        plt.title('Numerical Solution by Neural Network(MLP)', fontsize=16)
        plt.legend()
        plt.grid(True)
        plt.savefig("./img/mlp.png")
        # plt.show()
    
    stability_str = ""
    if stability:
        stability_str = "_p"
    
    output_array = np.column_stack([x_eval, y_pred])
    np.savetxt(
        f'./outputs/points/mlp{stability_str}.csv',
        output_array,
        delimiter=',',
        fmt='%.6f',
        header='x,y0',
        comments=''
    )

    return x_eval, y_pred

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Neural ODE (MLP) solver')
    parser.add_argument('x0', type=float, help='Initial x value')
    parser.add_argument('y0', type=float, help='Initial y value')
    parser.add_argument('y0_prime', type=float, help='Initial y\' value')
    parser.add_argument('--plot', action='store_true',
                      help='Enable plotting (disabled by default)')
    parser.add_argument('--stability', action='store_true',
                      help='Enable stability analysis (disabled by default)')
    
    args = parser.parse_args()

    solve_mlp(
        args.x0, 
        args.y0, 
        args.y0_prime, 
        plot=args.plot,
        stability=args.stability
    )