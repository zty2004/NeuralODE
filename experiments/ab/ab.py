import numpy as np
import matplotlib.pyplot as plt

def solve_ab(x0, y0, h, x_forward_end, x_backward_end):
    def f(x, y):
        y1, y2 = y
        dy1dx = y2
        dy2dx = -(1/x) * y2 - y1
        return np.array([dy1dx, dy2dx])

    def rk4_step(f, x, y, h):
        k1 = f(x, y)
        k2 = f(x + h/2, y + h/2 * k1)
        k3 = f(x + h/2, y + h/2 * k2)
        k4 = f(x + h, y + h * k3)
        return y + h/6 * (k1 + 2*k2 + 2*k3 + k4)

    def adams_bashforth(x, y, h, f3, f2, f1, f0):
        return y + (h/24) * (55*f0 - 59*f1 + 37*f2 - 9*f3)

    x_fwd = [x0]
    y_fwd = [y0.copy()]
    x = x0
    y = y0.copy()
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
        y = adams_bashforth(x, y, h, fl[hd % 4], fl[(hd + 1) % 4], fl[(hd + 2) % 4], fl[(hd + 3) % 4])
        x += h
        fl[hd % 4] = f(x, y)
        hd += 1
        x_fwd.append(x)
        y_fwd.append(y)

    x_bwd = [x0]
    y_bwd = [y0.copy()]
    x = x0
    y = y0.copy()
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
        y = adams_bashforth(x, y, -h, fl[hd % 4], fl[(hd + 1) % 4], fl[(hd + 2) % 4], fl[(hd + 3) % 4])
        x -= h
        fl[hd % 4] = f(x, y)
        hd += 1
        x_bwd.append(x)
        y_bwd.append(y)

    x_all = np.array(x_bwd[::-1] + x_fwd[1:])
    y_all = np.array(y_bwd[::-1] + y_fwd[1:])
    return x_all, y_all

if __name__ == "__main__":
    x0 = 2.0
    y0 = np.array([0.5, 0.2])
    h = 0.05
    x_forward_end = 5.0
    x_backward_end = 1.0

    x_all, y_all = solve_ab(x0, y0, h, x_forward_end, x_backward_end)

    plt.figure(figsize=(10, 6), dpi=150)
    plt.plot(x_all, y_all[:, 0], label='y(x)')
    plt.scatter([x0], [y0[0]], color='red', label='Initial Condition')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('AB Solution')
    plt.grid(True)
    plt.legend()
    plt.savefig("ab.png")
    plt.show()