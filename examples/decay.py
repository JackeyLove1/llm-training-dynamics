import torch

for optim, expected in [(torch.optim.Adam, [0.9, 9.9]),
                        (torch.optim.AdamW, [0.99, 9.9])]:
    w = torch.tensor([1., 10.], requires_grad=True)
    w.grad = torch.zeros_like(w)
    optim([w], lr=0.1, weight_decay=0.1).step()
    print(optim.__name__, w.detach())
    assert torch.allclose(w, torch.tensor(expected))
