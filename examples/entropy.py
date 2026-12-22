import torch

s = torch.tensor([0., 1.2, 2.1, .8, 1.6], dtype=torch.float64)
for scale in (0., 1., 4., 12.):
    a = torch.tensor(scale, dtype=s.dtype, requires_grad=True)
    logp = (a*s).log_softmax(0)
    p = logp.exp()
    H = -(p*logp).sum()
    slope, = torch.autograd.grad(H, a)
    expected = -a * (p @ (s - p @ s).square())
    torch.testing.assert_close(slope, expected)
    print(scale, H.item(), H.exp().item())
