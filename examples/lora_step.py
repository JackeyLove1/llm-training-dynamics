import torch

torch.manual_seed(4)
d, k, r, scale, eta = 5, 4, 2, 1.5, .1
W = torch.randn(d, k, dtype=torch.double)
A = torch.randn(r, k, dtype=W.dtype, requires_grad=True)
B = torch.zeros(d, r, dtype=W.dtype, requires_grad=True)
target = torch.randn_like(W)
loss = .5 * (W + scale*B@A - target).square().sum()
dA, dB = torch.autograd.grad(loss, (A, B))
G = W - target
assert dA.norm() == 0 and dB.norm() > 0
torch.testing.assert_close(dB, scale*G@A.T)
update = scale*(B-eta*dB)@(A-eta*dA)
torch.testing.assert_close(update, -eta*scale**2*G@A.T@A)
print(dA.norm().item(), dB.norm().item(), torch.linalg.matrix_rank(update).item())
assert torch.linalg.matrix_rank(update) <= r
