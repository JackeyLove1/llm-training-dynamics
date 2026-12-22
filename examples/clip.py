import torch

w = torch.tensor(0., requires_grad=True)
((w-10)**2 / 2).backward()
before = torch.nn.utils.clip_grad_norm_([w], 1., error_if_nonfinite=True)
step = -.1 * w.grad
print(before.item(), step.item())
assert abs(step.item() - .1) < 1e-6
