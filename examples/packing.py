import torch

doc = torch.tensor([0, 0, 1, 1, 1])
causal = torch.ones(5, 5, dtype=torch.bool).tril()
blocked = causal & (doc[:, None] == doc[None, :])
for mask in (causal, blocked):
    # 所有允许位置的分数都为 0，即取可见值的平均数
    p = torch.zeros(5, 5).masked_fill(~mask, -torch.inf).softmax(-1)
    before = torch.arange(5.)
    after = before.clone()
    after[:2] += 10
    change = ((p @ after) - (p @ before))[2:]
    print(change)
    assert (change.abs().max().item() == 0) == (mask is blocked)
assert (doc[:-1] == doc[1:]).tolist() == [True, False, True, True]
