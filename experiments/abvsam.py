from am.am import solve_am
from ab.ab import solve_ab
import numpy as np
import matplotlib.pyplot as plt

x0 = 2.0
y0 = np.array([0.5, 0.2])
h = 0.05
x_forward_end = 5.0
x_backward_end = 1.0

x_all_am, y_all_am = solve_am(x0, y0, h, x_forward_end, x_backward_end)
x_all_ab, y_all_ab = solve_ab(x0, y0, h, x_forward_end, x_backward_end)

print(y_all_am - y_all_ab)

plt.figure(figsize=(12, 6))
plt.plot(x_all_am, y_all_am[:, 0], 'b-', linewidth=2, label='AM Solution')
plt.plot(x_all_ab, y_all_ab[:, 0], 'r--', linewidth=2, label='AB Solution')
plt.scatter([x0], [y0[0]], color='k', label='Initial Condition', zorder=5)
plt.xlabel('x')
plt.ylabel('y(x)')
plt.title('Comparison of Solutions')
plt.legend()
plt.grid(True)
plt.savefig('abvsam.png', dpi=300)
plt.show()