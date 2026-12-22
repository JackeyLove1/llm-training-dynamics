import torch

x = torch.tensor([1., 3., -1.], dtype=torch.float64)
d = x.numel()
I = torch.eye(d, dtype=x.dtype)
for A in (I - torch.ones_like(I) / d, I):
    def norm(z):
        u = A @ z
        return u / (u.square().mean() + 1e-5).sqrt()
    y = norm(x)
    s = ((A @ x).square().mean() + 1e-5).sqrt()
    J = (A - torch.outer(y, y) / d) / s
    actual = torch.autograd.functional.jacobian(norm, x)
    print(torch.linalg.eigvalsh(actual))
    torch.testing.assert_close(actual, J)
