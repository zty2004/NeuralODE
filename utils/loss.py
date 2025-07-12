import torch

def loss_function(model, x, initial_value=None):
    x.requires_grad_(True)

    y = model(x)

    # first derivative
    dy_dx = torch.autograd.grad(
        outputs=y,
        inputs=x,
        grad_outputs=torch.ones_like(y),
        create_graph=True
    )[0]

    # second derivative
    d2y_dx2 = torch.autograd.grad(
        outputs=dy_dx,
        inputs=x,
        grad_outputs=torch.ones_like(y),
        create_graph=True
    )[0]

    residual = x**2 * d2y_dx2 + x * dy_dx + x**2 * y
    loss =  torch.mean(residual**2)

    initial_loss = 0.0
    if initial_value is not None:
        initial_x = torch.tensor([[initial_value["x"]]], dtype=torch.float32, requires_grad=True)
        initial_y = model(initial_x)

        initial_loss += (initial_y - initial_value["y"])**2

        if "dy_dx" in initial_value:
            initial_dy_dx = torch.autograd.grad(
                outputs=initial_y,
                inputs=initial_x,
                grad_outputs=torch.ones_like(initial_y),
                create_graph=True
            )[0]
            initial_loss += (initial_dy_dx - initial_value["dy_dx"])**2
    
    return loss + initial_loss