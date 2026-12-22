import torch

torch.manual_seed(3)
for n in (256, 1024, 4096):
    x = torch.randint(0, 2, (n,)).double()*2 - 1
    initial = torch.randn(n, dtype=torch.float64) / n**.5
    for lr in (.001, .001*256/n):
        w = initial.clone().requires_grad_()
        (w @ x).backward()  # 上游梯度为 1
        torch.optim.Adam([w], lr=lr).step()
        change = (w.detach() - initial) @ x
        print(n, lr, change.item())
        assert abs(change.item() + lr*n) < 1e-6
