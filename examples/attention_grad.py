import torch

torch.manual_seed(8)
q = torch.randn(4, requires_grad=True)
K = torch.randn(3, 4, requires_grad=True)
V = torch.randn(3, 2, requires_grad=True)
g = torch.tensor([1., -2.])
p = (K @ q / 2).softmax(0)
o = p @ V
delta = p * ((V - o) @ g)
manual = (K.T @ delta / 2, torch.outer(delta, q) / 2, torch.outer(p, g))
auto = torch.autograd.grad(o @ g, (q, K, V))
for a, b in zip(manual, auto):
    torch.testing.assert_close(a, b)
print(p, delta.sum().item())
