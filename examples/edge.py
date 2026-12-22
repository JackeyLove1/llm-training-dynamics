import torch

p = torch.tensor([.01, 2.], dtype=torch.double, requires_grad=True)
history = []
def loss(v):
    x, y = v
    return .5 * (1 + y*y) * x*x

for t in range(21):
    L = loss(p)
    H = torch.autograd.functional.hessian(loss, p)
    top = torch.linalg.eigvalsh(H)[-1]
    history.append(L.item())
    if t in (0, 8, 10, 11, 12, 16, 20):
        print(t, L.item(), H[0, 0].item(), top.item())
    g, = torch.autograd.grad(L, p)
    with torch.no_grad():
        p -= .5*g
assert history.index(max(history)) == 11
assert history[11] > 1000 * history[0] and history[-1] < history[0]
