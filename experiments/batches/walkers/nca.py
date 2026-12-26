"""
A small neural cellular automaton: input one-hot (wall or border, seed, empty), hidden channels start at 0, one shared 3 x 3 step repeated, the output colour (none, 3, 4) read from the state at the end.
Loss on empty cells of the training pairs. Trained with Adam until the time is over.
"""
import torch, time, numpy as np
torch.set_num_threads(1); torch.set_flush_denormal(True); S = 14
class Net(torch.nn.Module):
    def __init__(s, c, h, cross, gate):
        super().__init__(); s.a = torch.nn.Conv2d(c + 3, h, 3, padding=1); s.b = torch.nn.Conv2d(h, c * (2 if gate else 1), 1); s.c = c; s.gate = gate; s.out = torch.nn.Conv2d(c, 3, 1); s.cross = cross
        torch.nn.init.normal_(s.b.weight, 0, .01 if not gate else .1); torch.nn.init.zeros_(s.b.bias)
        m = torch.tensor([[0., 1, 0], [1, 1, 1], [0, 1, 0]]); s.register_buffer('m', m if cross else torch.ones(3, 3))
    def forward(s, x, T, every=0):
        z = torch.zeros(len(x), s.c, S, S); outs = []; w = s.a.weight * s.m
        for t in range(T):
            d = s.b(torch.relu(torch.nn.functional.conv2d(torch.cat([z, x], 1), w, s.a.bias, padding=1)))
            if s.gate: u, g = d.chunk(2, 1); g = torch.sigmoid(g - 1); z = z * (1 - g) + g * torch.tanh(u)
            else: z = torch.clamp(z + d, -3, 3)
            if every and t % every == every - 1: outs.append(s.out(z))
        return outs if every else s.out(z)
def prep(X): X = torch.tensor(X.reshape(-1, S, S)); return torch.stack([X == 1, X == 2, X == 0], 1).float()
def train(X, Y, Z, seconds, seed, c=16, h=64, T=24, lr=2e-3, cross=1, gate=1, every=0, wd=0., noise=0., weight=1., mirror=0):
    end = time.time() + seconds; torch.manual_seed(seed); n = Net(int(c), int(h), int(cross), int(gate)); o = torch.optim.AdamW(n.parameters(), lr, weight_decay=wd); x = prep(X); y = torch.tensor(np.maximum(Y.reshape(-1, S, S) - 2, 0) * (Y.reshape(-1, S, S) > 2)); free = torch.tensor(X.reshape(-1, S, S) == 0).float(); it = 0; t0 = time.time(); w = torch.tensor([1., weight, weight]); T = int(T)
    while time.time() < end:
        f = min(1., (time.time() - t0) / seconds)
        for g in o.param_groups: g['lr'] = lr * min(1, (it + 1) / 20) * (1 if f < .6 else max(.05, (1 - f) / .4))
        k = T + int(torch.randint(0, 5, (1,))) if it % 2 else T; out = n(x, k, int(every)); out = out if every else [out]
        l = sum((torch.nn.functional.cross_entropy(q, y, weight=w, reduction='none') * free).sum() / free.sum() for q in out[-3:]) / len(out[-3:]); o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(), 1.); o.step(); it += 1
    def ans(X):
        with torch.no_grad(): p = n(prep(X), T + 2).argmax(1).numpy()
        p = np.where(p > 0, p + 2, 0).reshape(len(X), -1); return np.where(X == 0, p, X)
    return ans(Z), dict(iters=it, loss=float(l.detach()), fit=int((ans(X) != Y).sum()))
