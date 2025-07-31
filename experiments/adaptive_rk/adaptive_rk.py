import numpy as np
import matplotlib.pyplot as plt
import argparse

# define the system of ODEs
def f(x, y):
    y1, y2 = y
    dy1dx = y2
    dy2dx = -(1 / x) * y2 - y1
    return np.array([dy1dx, dy2dx])

# adaptive RK
def adaptive_rk45_step(f, x, y, h, tol=1e-6):
    k1 = f(x, y)
    k2 = f(x + h/5, y + h * (k1 * 1/5))
    k3 = f(x + 3*h/10, y + h * (3/40*k1 + 9/40*k2))
    k4 = f(x + 4*h/5, y + h * (44/45*k1 - 56/15*k2 + 32/9*k3))
    k5 = f(x + 8*h/9, y + h * (19372/6561*k1 - 25360/2187*k2 + 64448/6561*k3 - 212/729*k4))
    k6 = f(x + h, y + h * (9017/3168*k1 - 355/33*k2 + 46732/5247*k3 + 49/176*k4 - 5103/18656*k5))
    k7 = f(x + h, y + h * (35/384*k1 + 0*k2 + 500/1113*k3 + 125/192*k4 - 2187/6784*k5 + 11/84*k6))

    y_next = y + h * (35/384*k1 + 500/1113*k3 + 125/192*k4 - 2187/6784*k5 + 11/84*k6)
    z_next = y + h * (5179/57600*k1 + 7571/16695*k3 + 393/640*k4 - 92097/339200*k5 + 187/2100*k6 + 1/40*k7)

    error = np.linalg.norm(y_next - z_next)
    return y_next, error


# adaptive RK driver
def integrate_adaptive(f, x0, y0, x_end, h_init=0.05, tol=1e-6, forward=True):
    x = x0
    y = y0.copy()
    x_values = [x]
    y_values = [y.copy()]
    h = h_init

    while (x < x_end if forward else x > x_end):
        if forward:
            h = min(h, x_end - x)
        else:
            h = min(h, x - x_end)
            h = -abs(h)

        y_temp, error = adaptive_rk45_step(f, x, y, h, tol)

        if error < tol:
            x += h
            y = y_temp
            x_values.append(x)
            y_values.append(y)
            h *= min(2, (tol / error)**0.25) # Increase h carefully
        else:
            h *= max(0.1, (tol / error)**0.25) # Reduce h conservatively

    return np.array(x_values), np.array(y_values)

def main(x0, y0, y0_prime, plot=False, stability=False):
    y_init = np.array([y0, y0_prime])
    
    # integrate forward and backward
    x_fwd, y_fwd = integrate_adaptive(f, x0, y_init, 5.0, h_init=0.05, tol=1e-6, forward=True)
    x_bwd, y_bwd = integrate_adaptive(f, x0, y_init, 1.0, h_init=0.05, tol=1e-6, forward=False)
    
    # merge and sort both directions
    x_all = np.concatenate((x_bwd[::-1], x_fwd[1:]))
    y_all = np.concatenate((y_bwd[::-1], y_fwd[1:]))
    
    # stability flag for filename
    stability_str = "_p" if stability else ""
    
    # plot
    if plot:
        plt.figure(figsize=(10, 6), dpi=150)
        plt.xlim(1.0, 5.0)
        plt.plot(x_all, y_all[:, 0], label='y(x)', color='blue')
        plt.scatter([x0], [y0], color='red', label=f'Initial Condition (x={x0}, y={y0}, y\'={y0_prime})', zorder=5)
        plt.xlabel('x')
        plt.ylabel('y')
        plt.title('Numerical Solution by Adaptive RK45', fontsize=16)
        plt.grid(True)
        plt.legend()
        plt.savefig("./img/adaptive_rk.png")
        plt.close()
    
    # save data (always save regardless of plot flag)
    output_array = np.column_stack([x_all, y_all])
    np.savetxt(
        f'./outputs/points/adaptive_rk{stability_str}.csv',
        output_array,
        delimiter=',',
        fmt='%.6f',
        header='x,y0,y0_prime',
        comments=''
    )
    
    return x_all, y_all

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Adaptive RK45 ODE solver')
    parser.add_argument('x0', type=float, help='Initial x value')
    parser.add_argument('y0', type=float, help='Initial y value')
    parser.add_argument('y0_prime', type=float, help='Initial y\' value')
    parser.add_argument('--plot', action='store_true',
                      help='Enable plotting (disabled by default)')
    parser.add_argument('--stability', action='store_true',
                      help='Enable stability analysis (disabled by default)')
    
    args = parser.parse_args()

    main(
        args.x0, 
        args.y0, 
        args.y0_prime, 
        plot=args.plot,
        stability=args.stability
    )