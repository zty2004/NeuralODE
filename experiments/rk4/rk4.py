import numpy as np
import matplotlib.pyplot as plt
import argparse

# define the system of ODEs
def f(x, y):
    y1, y2 = y
    dy1dx = y2
    dy2dx = -(1 / x) * y2 - y1
    return np.array([dy1dx, dy2dx])

# rk4 step
def rk4_step(f, x, y, h):
    k1 = f(x, y)
    k2 = f(x + h/2, y + h/2 * k1)
    k3 = f(x + h/2, y + h/2 * k2)
    k4 = f(x + h, y + h * k3)
    return y + h/6 * (k1 + 2*k2 + 2*k3 + k4)

def solve_rk4(x0, y0, y0_prime, h=0.05, x_forward_end=5.0, x_backward_end=1.0, plot=False, stability=False):
    y_init = np.array([y0, y0_prime])
    
    # Forward integration
    x_fwd = [x0]
    y_fwd = [y_init.copy()]
    x = x0
    y = y_init.copy()

    while x < x_forward_end:
        y = rk4_step(f, x, y, h)
        x += h
        x_fwd.append(x)
        y_fwd.append(y)

    # Backward integration (using negative h)
    x_bwd = [x0]
    y_bwd = [y_init.copy()]
    x = x0
    y = y_init.copy()

    while x > x_backward_end:
        y = rk4_step(f, x, y, -h)
        x -= h
        x_bwd.append(x)
        y_bwd.append(y)

    # merge and sort both directions
    x_all = np.array(x_bwd[::-1] + x_fwd[1:])  # Avoid duplicate at initial x
    y_all = np.array(y_bwd[::-1] + y_fwd[1:])
    
    # stability flag for filename
    stability_str = "_p" if stability else ""
    
    # Plotting
    if plot:
        plt.figure(figsize=(10, 6), dpi=150)
        plt.xlim(1.0, 5.0)
        plt.plot(x_all, y_all[:, 0], label='y(x)', color='blue')
        plt.scatter([x0], [y0], color='red', 
                   label=f'Initial Condition (x={x0}, y={y0}, y\'={y0_prime})', zorder=5)
        plt.xlabel('x')
        plt.ylabel('y')
        plt.title('Numerical Solution by RK4', fontsize=16)
        plt.grid(True)
        plt.legend()
        plt.savefig("./img/rk4.pdf")
        plt.close()
    
    # Save data (always save regardless of plot flag)
    output_array = np.column_stack([x_all, y_all])
    np.savetxt(
        f'./outputs/points/rk4{stability_str}.csv',
        output_array,
        delimiter=',',
        fmt='%.6f',
        header='x,y0,y0_prime',
        comments=''
    )
    
    return x_all, y_all

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='RK4 ODE solver')
    parser.add_argument('x0', type=float, help='Initial x value')
    parser.add_argument('y0', type=float, help='Initial y value')
    parser.add_argument('y0_prime', type=float, help='Initial y\' value')
    parser.add_argument('--plot', action='store_true',
                      help='Enable plotting (disabled by default)')
    parser.add_argument('--stability', action='store_true',
                      help='Enable stability analysis (disabled by default)')
    
    args = parser.parse_args()
    
    solve_rk4(
        args.x0, 
        args.y0, 
        args.y0_prime, 
        plot=args.plot,
        stability=args.stability
    )