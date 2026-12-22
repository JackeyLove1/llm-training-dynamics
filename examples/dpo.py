import torch
from torch.nn.functional import logsigmoid

beta = .5
ref = torch.tensor([.4, .3, .3], dtype=torch.double).log()
for probs in [[.4, .3, .3], [.3, .1, .6], [.1, .6, .3]]:
    z = torch.tensor(probs, dtype=torch.double).log().requires_grad_()
    logp = z.log_softmax(0)
    margin = (logp[0]-ref[0]) - (logp[1]-ref[1])
    loss = -logsigmoid(beta*margin)
    dm, dz = torch.autograd.grad(loss, (margin, z))
    torch.testing.assert_close(dm, -beta * torch.sigmoid(-beta*margin))
    torch.testing.assert_close(dz, torch.stack([dm, -dm, 0*dm]))
    print(probs, margin.item(), loss.item(), dm.item())
