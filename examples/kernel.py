import torch

# 两个单位样本，内积 0.8。损失按样本求和后乘 1/2。
X = torch.tensor([[1., 0.], [.8, .6]], dtype=torch.double)
K = X @ X.T
eta = .4
for y, lam in (([1., 1.], 1.8), ([1., -1.], .2)):
    y = torch.tensor(y, dtype=X.dtype)
    w = torch.zeros(2, dtype=X.dtype, requires_grad=True)
    r = -y
    for _ in range(10):
        loss = .5 * (X @ w - y).square().sum()
        g, = torch.autograd.grad(loss, w)
        with torch.no_grad():
            w -= eta*g
        r = r - eta*K @ r
        torch.testing.assert_close(X @ w - y, r)
    ratio = r.norm() / y.norm()
    print(lam, ratio.item())
    torch.testing.assert_close(ratio, torch.tensor(abs(1-eta*lam)**10, dtype=X.dtype))
