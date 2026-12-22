import torch

def loss(p):
    x, y = p
    return x**2 - y**2

p = torch.zeros(2)
H = torch.autograd.functional.hessian(loss, p)
print(torch.linalg.eigvalsh(H))
assert H.diag().tolist() == [2, -2]
for y in (0.0, 1e-4):
    print("after 40 steps:", 0.8**40, y * 1.2**40)
