import torch

g = torch.tensor([100., 1.])
m = 0.1 * g
v = 0.001 * g.square()
step = (m / (1 - 0.9)) / ((v / (1 - 0.999)).sqrt() + 1e-8)
print(step)
assert torch.allclose(step, torch.ones_like(g))
