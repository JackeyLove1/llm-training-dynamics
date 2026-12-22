import torch
from torch.nn.functional import layer_norm

x = torch.tensor([1., 3., -1.], dtype=torch.float64, requires_grad=True)
pre = x + 0 * layer_norm(x, (3,))
post = layer_norm(x + 0*x, (3,))
for y, expected in [(pre, 1.), (post, 0.)]:
    g, = torch.autograd.grad(y.sum(), x)
    print(g)
    torch.testing.assert_close(g, torch.full_like(x, expected))
