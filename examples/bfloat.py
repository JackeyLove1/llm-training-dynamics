import torch

low = torch.tensor(1., dtype=torch.bfloat16)
master = low.float()
for _ in range(100):
    low = (low.float() + .001).bfloat16()
    master += .001
print(low.item(), master.item(), master.bfloat16().item())
assert low.item() == 1 and abs(master.item() - 1.1) < 1e-5
