import torch

x = torch.tensor([.7, -.3], dtype=torch.double, requires_grad=True)
# H = [[2, 1], [1, -4]]，常数项使局部高度不影响曲率
loss = 2 + x[0]**2 + x[0]*x[1] - 2*x[1]**2
g, = torch.autograd.grad(loss, x, create_graph=True)

def hv(v):
    return torch.autograd.grad(g @ v.detach(), x, retain_graph=True)[0]

H = torch.tensor([[2., 1.], [1., -4.]], dtype=x.dtype)
v = torch.ones_like(x)
torch.testing.assert_close(hv(v), H @ v)
for _ in range(50):
    z = hv(v)
    v = z / z.norm()
rayleigh = v @ hv(v)
print("power:", rayleigh.item(), "spectrum:", torch.linalg.eigvalsh(H))
torch.testing.assert_close(rayleigh, torch.linalg.eigvalsh(H)[0])
probes = torch.tensor([[1., 1.], [1., -1.]], dtype=x.dtype)
estimates = torch.stack([r @ hv(r) for r in probes])
print(estimates)
torch.testing.assert_close(estimates.mean(), H.trace())
