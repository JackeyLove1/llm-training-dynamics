"""CPU experiment. Run from the project root to refresh the chart."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn

parser = argparse.ArgumentParser()
parser.add_argument("--control", action="store_true")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
torch.manual_seed(args.seed)
torch.set_num_threads(1)
p = 31
a, b = torch.cartesian_prod(torch.arange(p), torch.arange(p)).T
x = nn.functional.one_hot(torch.stack([a, b], 1), p).float().flatten(1)
y = (a + b) % p
order = torch.randperm(p*p)
cut = int(0.5*p*p)
train, test = order[:cut], order[cut:]
net = nn.Sequential(nn.Linear(2*p, 256), nn.ReLU(), nn.Linear(256, p))
opt = torch.optim.AdamW(net.parameters(), lr=.01, weight_decay=0. if args.control else 1.)
X, Y = x[train], y[train]
loss = nn.CrossEntropyLoss()
history = []

@torch.no_grad()
def measure(indices):
    z = net(x[indices])
    t = y[indices]
    return [round(u.item(), 6) for u in (loss(z, t), (z.argmax(1) == t).float().mean())]

steps = 12000
for step in range(steps + 1):
    if step % 20 == 0:
        history.append([step, *measure(train), *measure(test)])
        if step % 500 == 0:
            print(history[-1])
    if step == steps:
        break
    opt.zero_grad()
    loss(net(X), Y).backward()
    opt.step()

name = "control" if args.control else "grokking"
suffix = "" if args.seed == 42 else f"-{args.seed}"
out = Path(__file__).resolve().with_name(name + suffix + ".json")
out.write_text(json.dumps(history) + "\n")
for col in (2, 4):
    print("first >= 95%:", next((r[0] for r in history if r[col] >= .95), None))

# 若预测 c 与某个训练对共享第一个操作数，训练中一定有 (a, c-a)。
seen = torch.zeros(p, p, dtype=torch.bool)
seen[a[train], b[train]] = True
i, j = a[test], b[test]
def both(c):
    return seen[i, (c-i) % p] & seen[(c-j) % p, j]

with torch.no_grad():
    guessed = net(x[test]).argmax(1)
    candidates = torch.arange(p)[:, None]
    assert not both(y[test]).any()
    print("both seen:", both(guessed).sum().item(), "/", len(test))
    # 从 30 个错误类别中均匀抽取时的精确基准。
    print("uniform wrong baseline:", both(candidates).sum().item() / ((p-1)*len(test)))
