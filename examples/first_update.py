import torch

torch.manual_seed(2)
w0 = torch.randn(4096)
w0 = 0.02 * w0 / w0.square().mean().sqrt()
for lr in (0.002, 0.002 / 100):
    w = w0.clone().requires_grad_()
    w.grad = torch.ones_like(w)
    torch.optim.Adam([w], lr=lr).step()
    ratio = (w.detach() - w0).norm() / w0.norm()
    print(ratio.item())
    assert abs(ratio.item() - lr / 0.02) < 1e-6
