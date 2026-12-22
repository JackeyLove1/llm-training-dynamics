import torch

a = torch.tensor([1., 2.])
for diag in ([1., 1.], [4., 1.]):
    direction = torch.tensor(diag) * a
    w = torch.zeros(2)
    for _ in range(50):
        w -= 0.1 * (w @ a - 1) * direction
    print(w)
    assert torch.allclose(w, direction / (a @ direction))
