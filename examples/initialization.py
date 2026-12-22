import torch

torch.manual_seed(4)
torch.set_num_threads(1)
n = 256
x = torch.randn(128, n, requires_grad=True)
weights = [torch.randn(n, n) / n**0.5 for _ in range(8)]
upstream = torch.randn_like(x)
moments, backward = [], []
for gain in (1., 2**0.5):
    h = x
    for w in weights:
        h = (h @ (gain * w).T).relu()
    dx, = torch.autograd.grad(h, x, upstream)
    moments.append(h.detach().square().mean())
    backward.append(dx.square().mean())
    print("forward, backward:", moments[-1].item(), dx.square().mean().item())
for values in (moments, backward):
    torch.testing.assert_close(values[1] / values[0], torch.tensor(256.))

w = torch.tensor([2., -1., -1.])
assert w.mean() == 0 and w.square().mean() == 2
torch.testing.assert_close(w.relu().square().mean(), torch.tensor(4/3))
