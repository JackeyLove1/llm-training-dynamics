import torch

for skip, a, scale in [(0, .1, 1.), (1, .1, 1.), (1, .1, 1/32), (1, -1., 1.)]:
    x = torch.tensor(1., dtype=torch.float64, requires_grad=True)
    h = x
    for _ in range(32):
        h = skip*h + scale*a*h
    h.backward()
    exact = (skip + scale*a)**32
    print(skip, a, scale, x.grad.item())
    assert abs(x.grad.item() - exact) <= 1e-12 * abs(exact)
