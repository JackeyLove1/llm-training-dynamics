import torch

torch.manual_seed(11)
for B in [1, 16, 64]:
    z = torch.randn(20000, B)
    common = torch.randn(20000, 1)
    for rho in (0., .1):
        noise = (1-rho)**.5 * z + rho**.5 * common
        measured = noise.mean(1).var().item()
        theory = (1 + (B-1)*rho) / B
        print(B, rho, measured, theory)
        assert abs(measured / theory - 1) < .05
