import torch

H = torch.diag(torch.tensor([1., 9.]))
S = torch.eye(2)
for g, expected in [(torch.ones(2), 1.), (torch.tensor([2**.5, 0.]), 5.)]:
    simple = S.trace() / (g @ g)
    critical = (H @ S).trace() / (g @ H @ g)
    print(simple.item(), critical.item())
    torch.testing.assert_close(critical / simple, torch.tensor(expected))
