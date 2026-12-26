"""Opponent: x -> shared net -> bottleneck -> one small net per task that also sees x. Told: k. Adam, noise labels, early stopping on a fifth of the examples."""
import sys, time, json, itertools; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from shared_function import *
import torch, torch.nn as nn, torch.nn.functional as Fn
torch.set_num_threads(1)

class Readers(nn.Module):
    def __init__(s, T, i, h):
        super().__init__(); s.a = nn.Parameter(torch.randn(T, i, h) / i ** .5); s.b = nn.Parameter(torch.zeros(T, 1, h)); s.c = nn.Parameter(torch.randn(T, h, 1) / h ** .5); s.d = nn.Parameter(torch.zeros(T, 1, 1))
    def forward(s, z): return (torch.relu(z @ s.a + s.b) @ s.c + s.d)[..., 0]

def fit(mods, f, X, Y, lr, wd, steps, val=.2, l1=0.):
    """X (T,E,N) in -1 1. Keeps the weights best on the held-out fifth, separately for no one: one stopping time for all"""
    E = X.shape[1]; v = max(1, int(E * val)); ps = [p for m in mods for p in m.parameters()]; o = torch.optim.AdamW(ps, lr=lr, weight_decay=wd); best = (1e9, None)
    for i in range(steps):
        o.zero_grad(); l = Fn.binary_cross_entropy_with_logits(f(X[:, v:]), Y[:, v:]); (l + l1 * (sum(m.a.abs().sum((1, 2)).mean() for m in mods if isinstance(m, Readers)) if l1 else 0)).backward(); o.step()
        if i % 10 == 9:
            with torch.no_grad(): e = Fn.binary_cross_entropy_with_logits(f(X[:, :v]), Y[:, :v]).item()
            if e < best[0]: best = (e, [p.detach().clone() for p in ps])
    with torch.no_grad():
        for p, q in zip(ps, best[1]): p.copy_(q)
    return best[0]

def net(k, N, width, kind):
    K = 1 << k; o = K if kind == 'soft' else k if kind == 'sig' else 8
    s = nn.Sequential(nn.Linear(N, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, o)); q = {'soft': lambda z: torch.softmax(z, -1), 'sig': torch.sigmoid, 'lin': lambda z: z}[kind]
    return s, (lambda x: q(s(x))), o

def run(n, k, seed, T, E, width=64, kind='soft', lr=3e-3, wd=.1, steps=1500, h=16, starts=2, new=20, kinds=0, sizes=NEW, l1=0., nothing=0):
    w = World(seed, n, k, kinds=kinds, nothing=bool(nothing)); fs = [w.task() for _ in range(T)]; d = [w.data(f, E) for f in fs]; rng = np.random.default_rng([seed, 5]); torch.manual_seed(seed); t0 = time.time()
    ten = lambda X: torch.tensor(np.swapaxes(X, -1, -2) * 2. - 1, dtype=torch.float32)
    X, Y = ten(np.array([a for a, _ in d])), torch.tensor(np.array([b for _, b in d]), dtype=torch.float32); best = (1e9,)
    for _ in range(starts):
        s, g, o = net(k, w.N, width, kind); r = Readers(T, o + w.N, h); f = lambda x: r(torch.cat([g(x), x], -1)); e = fit([s, r], f, X, Y, lr, wd, steps, l1=l1)
        if e < best[0]: best = (e, s, g, r, o)
    e, s, g, r, o = best; Xn = rng.integers(0, 2, (T, w.N, 2000)); yn = np.array([w.clean(q, x) for q, x in zip(fs, Xn)])
    with torch.no_grad(): p = r(torch.cat([g(ten(Xn)), ten(Xn)], -1)).numpy() > 0
    R = dict(n=n, k=k, seed=seed, T=T, E=E, net=(width, kind, lr, wd, steps, h, l1), val=e, used=float((p != yn).mean()), seconds=round(time.time() - t0, 1))
    if not new: return R
    # the code of the bottleneck for every input, as a table: is it g, and is it good for the exact reader?
    allx = (np.arange(1 << w.N)[None] >> np.arange(w.N)[:, None]) & 1
    with torch.no_grad(): z = s(ten(allx)).numpy()
    code = z.argmax(1) if kind == 'soft' else ((z > 0) << np.arange(z.shape[1])).sum(1); M = np.zeros((max(code.max() + 1, w.K),) * 2); np.add.at(M, (code, w.g[column(allx, w.S)]), 1)
    from scipy.optimize import linear_sum_assignment as lsa
    i, j = lsa(-M); R['entries'] = float(M[i, j].sum() / len(code))
    w.pool = []; w.rng = np.random.default_rng([seed, 4242]); fresh = [w.task() for _ in range(new)]; out = np.zeros((new, len(sizes))); D = [w.data(q, max(sizes)) for q in fresh]; Q = rng.integers(0, 2, (new, w.N, 2000)); y = np.array([w.clean(q, x) for q, x in zip(fresh, Q)])
    for j, m in enumerate(sizes):
        A, B = ten(np.array([a[:, :m] for a, _ in D])), torch.tensor(np.array([b[:m] for _, b in D]), dtype=torch.float32); r = Readers(new, o + w.N, h)
        with torch.no_grad(): ga, gq = torch.cat([g(A), A], -1), torch.cat([g(ten(Q)), ten(Q)], -1)
        fit([r], lambda x: r(x), ga, B, lr, wd, 600, l1=l1)
        with torch.no_grad(): out[:, j] = ((r(gq).numpy() > 0) != y).mean(1)
    R['new'] = out.mean(0).round(4).tolist(); R['new_below_5'] = (out <= .05).mean(0).round(3).tolist(); R['all_seconds'] = round(time.time() - t0, 1); return R

if __name__ == '__main__':
    if sys.argv[1] == 'run': sys.argv.pop(1)
    if sys.argv[1] == 'tune':
        part = int(sys.argv[2]); rng = np.random.default_rng(200 + part); end = time.time() + 100
        while time.time() < end:
            c = dict(width=int(rng.choice([24, 32, 64])), kind=str(rng.choice(['soft', 'sig', 'lin'])), lr=float(rng.choice([3e-3, 1e-2, 3e-2])), wd=float(rng.choice([1., 3., 10.])), h=int(rng.choice([8, 16, 32])), l1=float(rng.choice([0, .003, .01, .03])), steps=int(rng.choice([1000, 2000])))
            r = [run(5, 2, s, 20, 200, starts=1, new=0, **c) for s in (7, 12)]; print(json.dumps((np.mean([x['used'] for x in r]), np.mean([x['val'] for x in r]), c, sum(x['seconds'] for x in r))), flush=True)
    else: print(json.dumps(run(**{a: (b if a == 'kind' else float(b) if '.' in b or 'e' in b else int(b)) for a, b in (x.split('=') for x in sys.argv[1:])})), flush=True)
