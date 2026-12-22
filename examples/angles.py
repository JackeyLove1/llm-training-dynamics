import torch

torch.manual_seed(7)
for d in (16, 64, 256, 1024):
    v = torch.randn(4096, d)
    cosine = v[:, 0] / v.norm(dim=1)
    rms = cosine.square().mean().sqrt().item()
    print(d, round(rms, 4), d ** -0.5)
    assert abs(rms * d**0.5 - 1) < 0.06
