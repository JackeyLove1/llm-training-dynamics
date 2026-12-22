import torch

a = torch.tensor([1., 0.], dtype=torch.double)
b = torch.tensor([-.5, 3**.5/2], dtype=torch.double)
for alpha, eta in [(.5, .1), (.9, .1), (.5, 3.)]:
    g = alpha*a + (1-alpha)*b
    for u in (a, b):
        actual = (u.square().sum() - (u-eta*g).square().sum()) / 2
        linear = eta * (u @ g)
        print(alpha, eta, linear.item(), actual.item())
        torch.testing.assert_close(actual, linear - .5*eta**2*(g @ g))
        if eta == 3.:
            assert linear > 0 and actual < 0
