import numpy as np
import matplotlib.pyplot as plt

# define the system of ODEs
def f(x, y):
    y1, y2 = y
    dy1dx = y2
    dy2dx = - (1 / x) * y2 - y1
    return np.array([dy1dx, dy2dx])

# rk4 step
def rk4_step(f, x, y, h):
    k1 = f(x, y)
    k2 = f(x + h/2, y + h/2 * k1)
    k3 = f(x + h/2, y + h/2 * k2)
    k4 = f(x + h, y + h * k3)
    return y + h/6 * (k1 + 2*k2 + 2*k3 + k4)

# initial condition
x0 = 2.0
y0 = np.array([0.5, 0.2])

h = 0.05
x_forward_end = 5.0
x_backward_end = 1.0

x_fwd = [x0]
y_fwd = [y0.copy()]
x = x0
y = y0.copy()

while x < x_forward_end:
    y = rk4_step(f, x, y, h)
    x += h
    x_fwd.append(x)
    y_fwd.append(y)

# PA that here we use negative h to find solution when x < 2
x_bwd = [x0]
y_bwd = [y0.copy()]
x = x0
y = y0.copy()

while x > x_backward_end:
    y = rk4_step(f, x, y, -h)
    x -= h
    x_bwd.append(x)
    y_bwd.append(y)

# merge and sort both directions
x_all = np.array(x_bwd[::-1] + x_fwd[1:])  # Avoid duplicate at x=2.0
y_all = np.array(y_bwd[::-1] + y_fwd[1:])

# plot
plt.figure(figsize=(10, 6), dpi = 150)
plt.xlim(1.0, 5.0)
plt.plot(x_all, y_all[:, 0], label='y(x)', color='blue')
plt.scatter([2.0], [0.5], color='red', label='Initial Condition (x=2, y=0.5)', zorder=5)
# plt.axvline(x=2.0, color='gray', linestyle='--', linewidth=1)
plt.xlabel('x')
plt.ylabel('y')
plt.title('Numerical Solution by RK4')
plt.grid(True)
plt.legend()
plt.savefig("./experiments/rk4/rk4.png")
plt.show()
