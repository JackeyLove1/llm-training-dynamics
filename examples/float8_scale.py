import torch

fmt = torch.float8_e4m3fn
x = torch.tensor([[1000., 500.], [.001, .002]])

def roundtrip(x, dim):
    a = x.abs().amax(dim=dim, keepdim=True)
    denom = torch.where(a == 0, 1., a)
    M = torch.finfo(fmt).max
    # 先除再乘，避免构造可能溢出的 M/a
    q = ((x / denom) * M).to(fmt)
    return (q.float() / M) * denom

whole = roundtrip(x, (0, 1))
block = roundtrip(x, 1)
print(whole, block)
assert whole[1, 0] == 0 and block[1, 0] > 0
tiny = torch.tensor([[1e-38, 0.], [0., 0.]])
restored = roundtrip(tiny, 1)
assert torch.isfinite(restored).all() and torch.equal(restored, tiny)
