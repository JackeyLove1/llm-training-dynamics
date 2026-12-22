"""One causal Transformer block on alternating token pairs. CPU only."""
import argparse
import math
import torch
from torch import nn
from torch.nn import functional as F

parser = argparse.ArgumentParser()
parser.add_argument("--warmup", type=int, default=20)
parser.add_argument("--peak", type=float, default=.003)
args = parser.parse_args()
torch.manual_seed(13)
torch.set_num_threads(1)
B, T, V, D, H, steps = 32, 12, 16, 32, 4, 200
assert 0 <= args.warmup < steps and args.peak > 0

def batch():
    pair = torch.randint(V, (B, 2))
    seq = pair[:, torch.arange(T + 1) % 2]
    return seq[:, :-1], seq[:, 1:]

class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.pos = nn.Parameter(.02 * torch.randn(T, D))
        self.norm1 = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3*D)
        self.out = nn.Linear(D, D)
        self.ff = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2*D),
                                nn.GELU(), nn.Linear(2*D, D))
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, V))
        self.register_buffer("mask", torch.ones(T, T, dtype=torch.bool).triu(1))

    def forward(self, ids, target):
        x = self.emb(ids) + self.pos
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, H, D//H).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(D//H)
        attn = scores.masked_fill(self.mask, -torch.inf).softmax(-1)
        mix = (attn @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.out(mix)
        logits = self.head(x + self.ff(x))
        loss = F.cross_entropy(logits[:, 1:].reshape(-1, V), target[:, 1:].reshape(-1))
        p = attn[:, :, -1].detach()
        entropy = -(p * p.clamp_min(1e-30).log()).sum(-1).mean()
        return loss, entropy

def lr(t):
    if t <= args.warmup:
        return args.peak * t / args.warmup
    u = (t - args.warmup) / (steps - args.warmup)
    return args.peak * (.1 + .9*(1 + math.cos(math.pi*u))/2)

def snapshot():
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach().clone()

net = TinyLM()
opt = torch.optim.AdamW(net.parameters(), lr=args.peak, weight_decay=.01)
probe = batch()
with torch.no_grad():
    initial = net(*probe)[0].item()
print(f"initial probe loss = {initial:.5f}")
print("step,tokens,lr,train_before,grad_before_clip,entropy,relative_update,probe_after")
for t in range(1, steps+1):
    opt.param_groups[0]["lr"] = lr(t)
    opt.zero_grad(set_to_none=True)
    loss, entropy = net(*batch())
    loss.backward()
    grad = nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    log = t in (1, 10, 20, 50, 100, 150, 200)
    if log:
        old = snapshot()
    opt.step()
    if log:
        with torch.no_grad():
            check = net(*probe)[0].item()
            ratio = (snapshot() - old).norm() / old.norm()
        print(f"{t},{B*(T-1)*t},{lr(t):.7f},{loss.item():.5f},{grad.item():.5f},"
              f"{entropy.item():.5f},{ratio.item():.6f},{check:.5f}")
        assert math.isfinite(check) and 0 <= entropy <= math.log(T) + 1e-5
