import torch

z = torch.tensor([1000., 0., -1000.])
shifted = z - z.max()
stable = shifted.exp().sum().log() - shifted[2]
naive = -(z.exp()[2] / z.exp().sum()).log()
print(naive, stable)
assert not torch.isfinite(naive)
torch.testing.assert_close(stable, -z.log_softmax(0)[2])
