"""Opponent for the fold: per task a learned vector for every item, one shared recurrent net and answer. Told: items and their order. New task: only its item vectors are learned."""
import sys, time, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from shared_fold import *
import torch, torch.nn as nn, torch.nn.functional as Fn
torch.set_num_threads(1)
class Net(nn.Module):
    def __init__(s, T, dim, hid, cell, squash):
        super().__init__(); s.e = nn.Parameter(torch.randn(T, 8, dim) * .5); s.c = (nn.GRU if cell == 'gru' else nn.RNN)(dim, hid, batch_first=True); s.o = nn.Linear(hid, 1); s.q = squash
    def forward(s, X, n):
        T, E, L = X.shape; z = s.e[torch.arange(T)[:, None, None], X]; z = torch.tanh(z) if s.q else z; h = s.c(z.reshape(T * E, L, -1))[0]; return s.o(h[torch.arange(T * E), n.reshape(-1) - 1]).reshape(T, E)
def fit(net, ps, X, n, Y, lr, wd, steps):
    v = max(1, X.shape[1] // 5); o = torch.optim.AdamW(ps, lr=lr, weight_decay=wd); best = (1e9, None)
    for i in range(steps):
        o.zero_grad(); Fn.binary_cross_entropy_with_logits(net(X[:, v:], n[:, v:]), Y[:, v:]).backward(); nn.utils.clip_grad_norm_(ps, 1.); o.step()
        if i % 10 == 9:
            with torch.no_grad(): e = Fn.binary_cross_entropy_with_logits(net(X[:, :v], n[:, :v]), Y[:, :v]).item()
            if e < best[0]: best = (e, [p.detach().clone() for p in ps])
    with torch.no_grad():
        for p, q in zip(ps, best[1]): p.copy_(q)
    return best[0]
def run(seed, Q, T, E, dim=2, hid=16, cell='gru', squash=1, lr=1e-2, wd=.1, steps=1000, starts=2, new=20):
    rng = np.random.default_rng([seed, Q, 31]); H = hidden_machine(rng, Q); gs = [hidden_g(rng) for _ in range(T)]; X, n, Y = (torch.tensor(np.array(a)) for a in zip(*[draw(rng, H, g, E, 1, LMAX) for g in gs])); Y = Y.float(); torch.manual_seed(seed); t0 = time.time(); best = (1e9,)
    for _ in range(starts):
        m = Net(T, dim, hid, cell, squash); e = fit(m, list(m.parameters()), X, n, Y, lr, wd, steps)
        if e < best[0]: best = (e, m)
    def err(m, hs, lo, hi):
        a = [draw(np.random.default_rng([seed, i, hi]), H, g, 1000, lo, hi, 0) for i, g in enumerate(hs)]; x, l, y = (torch.tensor(np.array(b)) for b in zip(*a))
        with torch.no_grad(): return ((m(x, l) > 0) != (y > 0)).float().mean(1).numpy()
    e, m = best; R = dict(seed=seed, Q=Q, T=T, E=E, net=[dim, hid, cell, squash, lr, wd, steps], val=e, used=float(err(m, gs, 1, LMAX).mean()), used_long=float(err(m, gs, LONG, LONG).mean()), seconds=round(time.time() - t0, 1))
    if new:
        hs = [hidden_g(rng) for _ in range(new)]; d = [draw(rng, H, g, max(SIZES), 1, LMAX) for g in hs]; R['new'], R['new_long'] = [], []
        for k in SIZES:
            x, l, y = (torch.tensor(np.array(b)) for b in zip(*[[q[:k] for q in a] for a in d])); f = Net(new, dim, hid, cell, squash); f.c, f.o = m.c, m.o; fit(f, [f.e], x, l, y.float(), .03, 0., 400); R['new'].append(round(float(err(f, hs, 1, LMAX).mean()), 4)); R['new_long'].append(round(float(err(f, hs, LONG, LONG).mean()), 4))
    R['all_seconds'] = round(time.time() - t0, 1); return R
if __name__ == '__main__':
    if sys.argv[1] == 'tune':
        rng = np.random.default_rng(int(sys.argv[2])); end = time.time() + 95
        while time.time() < end:
            c = dict(dim=1, hid=int(rng.choice([4, 6, 8, 12])), cell='gru', squash=int(rng.integers(2)), lr=float(rng.choice([1e-2, 3e-2, 1e-1])), wd=float(rng.choice([.01, .1, .3, 1.])), steps=int(rng.choice([500, 1000, 2000])))
            r = [run(s, 3, 20, 60, starts=1, new=0, **c) for s in (7, 12)]; print(json.dumps((float(np.mean([x['used'] for x in r])), float(np.mean([x['used_long'] for x in r])), c, sum(x['seconds'] for x in r))), flush=True)
    else: print(json.dumps(run(**{a: (b if a == 'cell' else float(b) if '.' in b or 'e' in b else int(b)) for a, b in (x.split('=') for x in sys.argv[2:])})), flush=True)
