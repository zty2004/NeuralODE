import numpy as np
import matplotlib.pyplot as plt
import argparse

def f(x, y):
    y1, y2 = y
    dy1dx = y2
    dy2dx = -(1 / x) * y2 - y1
    return np.array([dy1dx, dy2dx])

def Jinv(x, h):
    J = np.array([
        [1, -3 * h / 8],
        [3 * h / 8, 1 + (3 * h) / (8 * x)]])
    return np.linalg.inv(J)

def g(x, y_pred, y, h, f2, f1, f0):
    return y_pred - (3/8)*h*f(x, y_pred) - y - (h/24)*(19*f0 - 5*f1 + f2)

def norm_l2(x):
    return np.linalg.norm(x, ord=2)

def rk4_step(f, x, y, h):
    k1 = f(x, y)
    k2 = f(x + h/2, y + h/2 * k1)
    k3 = f(x + h/2, y + h/2 * k2)
    k4 = f(x + h, y + h * k3)
    return y + h/6 * (k1 + 2*k2 + 2*k3 + k4)

def adams_bashforth(x, y, h, f3, f2, f1, f0):
    return y + (h/24) * (55*f0 - 59*f1 + 37*f2 - 9*f3)

def adams_moulton(x, y_pred, y, h, f2, f1, f0):
    eps = 1e-6
    u = y_pred
    v = u - Jinv(x, h) @ g(x, u, y, h, f2, f1, f0)
    iter_num = 3  # Reduced iterations for efficiency
    while iter_num > 0 and norm_l2(u - v) >= eps:
        u = v
        v = u - Jinv(x, h) @ g(x, u, y, h, f2, f1, f0)
        iter_num -= 1
    return v

def solve_am(x0, y0, y0_prime, h=0.05, x_forward_end=5.0, x_backward_end=1.0, plot=False, stability=False):
    y_init = np.array([y0, y0_prime])
    
    # Forward integration
    x_fwd = [x0]
    y_fwd = [y_init.copy()]
    x = x0
    y = y_init.copy()
    fl = [f(x, y)]
    hd = 0

    for _ in range(3):
        y = rk4_step(f, x, y, h)
        x += h
        if x > x_forward_end:
            break
        x_fwd.append(x)
        y_fwd.append(y)
        fl.append(f(x, y))

    while x < x_forward_end:
        y_pred = adams_bashforth(x, y, h, fl[hd % 4], fl[(hd + 1) % 4], fl[(hd + 2) % 4], fl[(hd + 3) % 4])
        x += h
        y_corr = adams_moulton(x, y_pred, y, h, fl[(hd + 1) % 4], fl[(hd + 2) % 4], fl[(hd + 3) % 4])
        fl[hd % 4] = f(x, y_corr)
        hd += 1
        x_fwd.append(x)
        y_fwd.append(y_corr)
        y = y_corr

    # Backward integration
    x_bwd = [x0]
    y_bwd = [y_init.copy()]
    x = x0
    y = y_init.copy()
    fl = [f(x, y)]
    hd = 0

    for _ in range(3):
        y = rk4_step(f, x, y, -h)
        x -= h
        if x < x_backward_end:
            break
        x_bwd.append(x)
        y_bwd.append(y)
        fl.append(f(x, y))

    while x > x_backward_end:
        y_pred = adams_bashforth(x, y, -h, fl[hd % 4], fl[(hd + 1) % 4], fl[(hd + 2) % 4], fl[(hd + 3) % 4])
        x -= h
        y_corr = adams_moulton(x, y_pred, y, -h, fl[(hd + 1) % 4], fl[(hd + 2) % 4], fl[(hd + 3) % 4])
        fl[hd % 4] = f(x, y_corr)
        hd += 1
        x_bwd.append(x)
        y_bwd.append(y_corr)
        y = y_corr

    # Combine results
    x_all = np.array(x_bwd[::-1] + x_fwd[1:])
    y_all = np.array(y_bwd[::-1] + y_fwd[1:])
    
    # Stability flag for filename
    stability_str = "_p" if stability else ""
    
    # Plotting
    if plot:
        plt.figure(figsize=(10, 6), dpi=150)
        plt.plot(x_all, y_all[:, 0], label='y(x)', color='blue')
        plt.scatter([x0], [y0], color='red', 
                   label=f'Initial Condition (x={x0}, y={y0}, y\'={y0_prime})', zorder=5)
        plt.xlabel('x')
        plt.ylabel('y')
        plt.title('Numerical Solution by Adams-Moulton')
        plt.grid(True)
        plt.legend()
        plt.savefig("./img/am.png")
        plt.close()
    
    # Save data (always save regardless of plot flag)
    output_array = np.column_stack([x_all, y_all])
    np.savetxt(
        f'./outputs/points/am{stability_str}.csv',
        output_array,
        delimiter=',',
        fmt='%.6f',
        header='x,y0,y0_prime',
        comments=''
    )
    
    return x_all, y_all

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Adams-Moulton ODE solver')
    parser.add_argument('x0', type=float, help='Initial x value')
    parser.add_argument('y0', type=float, help='Initial y value')
    parser.add_argument('y0_prime', type=float, help='Initial y\' value')
    parser.add_argument('--plot', action='store_true',
                      help='Enable plotting (disabled by default)')
    parser.add_argument('--stability', action='store_true',
                      help='Enable stability analysis (disabled by default)')
    
    args = parser.parse_args()
    
    solve_am(
        args.x0, 
        args.y0, 
        args.y0_prime, 
        plot=args.plot,
        stability=args.stability
    )