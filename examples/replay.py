import torch
from torch.nn.functional import cross_entropy

torch.set_num_threads(1)
i = torch.arange(8)
targets = [(i+1) % 8, (i-1) % 8]

def run(order, tagged=False):
    logits = torch.zeros(2 if tagged else 1, 8, 8, requires_grad=True)
    def objective(task):
        return cross_entropy(logits[task if tagged else 0], targets[task])
    def measure():
        return [round(objective(t).item(), 4) for t in (0, 1)]
    opt = torch.optim.SGD([logits], lr=2.)
    for step, task in enumerate(order, 1):
        opt.zero_grad()
        objective(task).backward()
        opt.step()
        if step == 60:
            mid = measure()
    print(mid, "->", measure())
    return mid, measure()

blocked = [0]*60 + [1]*60
a, b = run(blocked)
_, c = run([0, 1]*60)
_, d = run(blocked, tagged=True)
assert b[0] > a[0] and c[0] < b[0] and max(d) < .1
