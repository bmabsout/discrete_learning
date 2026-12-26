"""Opponent for the number of shared functions: M shared nets, every task mixes them with learned weights (softmax, sharpened during training), its own small reader sees the mixture and x. Told: M = J + 1.
Same settings as the tuned network with one shared part. python modules_net.py KIND J E world [M] [heat] [lr]"""
import sys
from shared_count import *
from shared_net import Readers, torch, nn, Fn


def run(kind, J, E, seed, M, heat, lr, steps=2000, width=24, h=16, out=8, starts=3, T=24, none=6):
    ws = hidden(kind, J, seed); alone = World(seed + 7000000, 5, 2, nothing=True); rng = np.random.default_rng([seed, J, 88]); none = T if J == 0 else none
    use = rng.permutation(np.array([-1] * none + [i % J for i in range(T - none)] if J else [-1] * T)); fs = [(ws[u] if u >= 0 else alone) for u in use]; fs = [(w, w.make()) for w in fs]
    X = rng.integers(0, 2, (T, 12, E)); Y = np.array([w.clean(f, x) for (w, f), x in zip(fs, X)]) ^ (rng.random((T, E)) < .1); q = rng.integers(0, 2, (T, 12, 2000)); yq = np.array([w.clean(f, x) for (w, f), x in zip(fs, q)])
    ten = lambda a: torch.tensor(np.swapaxes(a, -1, -2) * 2. - 1, dtype=torch.float32); x, y, z = ten(X), torch.tensor(Y, dtype=torch.float32), ten(q); v = E // 5; torch.manual_seed(seed); best = (1e9,); t0 = time.time()
    for _ in range(starts):
        nets = nn.ModuleList([nn.Sequential(nn.Linear(12, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, out)) for _ in range(M)]); r = Readers(T, out + 12, h); a = nn.Parameter(torch.randn(T, M) * .1); ps = [*nets.parameters(), *r.parameters()]
        o = torch.optim.AdamW([dict(params=ps, weight_decay=3.), dict(params=[a], weight_decay=0.)], lr=lr); keep = None; low = 1e9
        f = lambda x, b: r(torch.cat([(torch.stack([n(x) for n in nets], -1) * torch.softmax(a * b, -1)[:, None, None]).sum(-1), x], -1))
        for i in range(steps):
            b = 1 + (heat - 1) * i / steps; o.zero_grad(); (Fn.binary_cross_entropy_with_logits(f(x[:, v:], b), y[:, v:]) + .003 * r.a.abs().sum((1, 2)).mean()).backward(); o.step()
            if i % 10 == 9:
                with torch.no_grad(): e = Fn.binary_cross_entropy_with_logits(f(x[:, :v], b), y[:, :v]).item()
                if e < low: low, keep = e, ([p.detach().clone() for p in ps + [a]], b)
        with torch.no_grad():
            for p, c in zip(ps + [a], keep[0]): p.copy_(c)
            if low < best[0]: best = (low, ((f(z, keep[1]).numpy() > 0) != yq).mean(1), a.argmax(1).numpy())
    low, e, got = best; m = np.array([[((got == i) & (use == j)).sum() for j in range(-1, J)] for i in range(M)]); i, j = lsa(-m); u = use >= 0
    return dict(kind=kind, J=J, E=E, world=seed, M=M, heat=heat, lr=lr, val=low, users=float(e[u].mean()) if u.any() else None, others=float(e[~u].mean()), assigned=int(m[i, j].sum()), modules_used=len(set(got.tolist())), seconds=round(time.time() - t0, 1))


if __name__ == '__main__': a = sys.argv; print(json.dumps(run(a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]) if len(a) > 5 else int(a[2]) + 1, float(a[6]) if len(a) > 6 else 5., float(a[7]) if len(a) > 7 else .01)), flush=True)
