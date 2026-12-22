import torch

w = torch.tensor(0., requires_grad=True)
y = torch.tensor([-4.] + [1.] * 9)
def losses(t):
    return .5 * (w-t).square()

def grad(loss):
    return torch.autograd.grad(loss, w)[0]

full = grad(losses(y).mean())
for k in (1, 5, 9):
    parts = (y[:k], y[k:])
    naive = sum(grad(losses(t).mean()) for t in parts) / 2
    w.grad = None
    for t in parts:
        (losses(t).sum() / y.numel()).backward()
    print(k, naive.item(), w.grad.item())
    torch.testing.assert_close(w.grad, full)
    if k == 1:
        assert naive == 1.5 and full == -.5
    sync = sum(grad(losses(t).sum()) for t in parts) / len(parts)
    torch.testing.assert_close(sync * len(parts) / y.numel(), full)
