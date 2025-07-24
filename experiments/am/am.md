### notes:

In Adams-Moulton method, we write

$$
\mathbf{y_{n+1}} = \mathbf{y_n} + \frac{h}{24} (9\mathbf{f}_{n+1} + 19\mathbf{f_n} - 5\mathbf{f_{n-1}} + \mathbf{f_{n-2}})
$$

Here

$$
\mathbf{y} = \begin{pmatrix}
    y_1\\
    y_2
\end{pmatrix}
$$

and

$$
\mathbf{f}(x, \mathbf{y}) = \begin{pmatrix}
    y_2\\
    -y_1-\frac{y_2}{x}
\end{pmatrix}
$$

We want to solve $\mathbf{y_{n+1}}$ because it is unknow. Solve it by newton's method. Define $\mathbf{g}(\mathbf{y}) = \mathbf{y} - \frac{3h}{8}\mathbf{f}(x, \mathbf{y}) - \mathbf{y_n} + \frac{h}{24} (19\mathbf{f_n} - 5\mathbf{f_{n-1}} + \mathbf{f_{n-2}})$ and we want to solve $\mathbf{g}(\mathbf{y}) = \mathbf{0}$.

$\mathbf{y}^{(k+1)} = \mathbf{y}^{(k)}-\mathbf{J}^{-1}(\mathbf{y}^{(k)})\mathbf{g}(\mathbf{y}^{(k)})$ where $\mathbf{J}^{-1}$ is the inverse of the Jacobian matrix.

We can get 

$$
\mathbf{J}^{-1} = \begin{pmatrix}
    -\frac{1}{x} & -1\\
    1 & 0
\end{pmatrix}
$$

so that 

$$y_1^{(k+1)} = y_1^{(k)} + g_1/x + g_2$$

$$y_2^{(k+1)} = y_2^{(k)} - g_1$$

In AM method, the initial value of Newton's method is given by AB method.
