import torch
from torch.nn.functional import cross_entropy

torch.manual_seed(5)
ids = torch.tensor([0, 1, 2, 3])  # 两个提示、答案、结束符
h = torch.randn(4, 3, requires_grad=True)
z = h.cumsum(0) @ torch.randn(3, 4)  # 前缀表示，行 t 只依赖 0 到 t
labels = ids.clone()
labels[:2] = -100
loss = cross_entropy(z[:-1], labels[1:], ignore_index=-100)
logp = z.log_softmax(-1)
torch.testing.assert_close(loss, -(logp[1, 2]+logp[2, 3])/2)
dz, dh = torch.autograd.grad(loss, (z, h))
print(dz.norm(dim=1), dh.norm(dim=1))
assert dz[0].norm() == 0 and dh[0].norm() > 0 and dh[-1].norm() == 0
