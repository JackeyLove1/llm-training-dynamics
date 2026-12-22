import torch

z = torch.tensor([0.5, 0.3, 0.2]).log().requires_grad_()
loss = -z.log_softmax(0)[0]
loss.backward()
print(z.grad)
assert torch.allclose(z.grad, torch.tensor([-0.5, 0.3, 0.2]))
with torch.no_grad():
    z -= 0.2 * z.grad
    after = -z.log_softmax(0)[0]
    print(loss.item(), after.item())
    assert after < loss
