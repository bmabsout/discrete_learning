"""
Several shared functions, or none. Every task is a mixture: with equal chance it reads the raw bits (no g) or one of the J shared functions:
   P(Y_t) = (P_raw + sum_j P(Y_t | g_j)) / (J + 1).   Total = - sum_t ln P(Y_t) + sum_j length(g_j).
Slot j is learned as in shared_function.py, but the loss of a task counts only as far as the slot explains it better than everything else (R_t = -ln of the rest):
   L' = -h ln(exp(-L / h) + exp(-R / h)); h falls from 64 to 1, where the change is the exact one. A slot is added while the total falls.
Worlds here lie also outside what the learner assumes.   python shared_slots.py check | run KIND T E seed
"""
import json, sys, time
from shared_function import *
COOL = np.array([64., 32., 16., 8., 4., 2.])


@njit(cache=True)
def soft(L, R, h):
    a, b = -L / h, -R / h; m = max(a, b); return -h * (m + math.log(math.exp(a - m) + math.exp(b - m)))


@njit(cache=True)
def descend_gated(D, g, K, H, lp, lr, R, cool, sweeps, seed):
    np.random.seed(seed); T, _, V, _ = D.shape; d = gather(D, g, K); Z = sums(d, H); Z1 = Z.copy(); L = np.zeros((T, K)); score = np.zeros(K)
    for it in range(len(cool) + sweeps):
        h = cool[it] if it < len(cool) else 1.; changed = 0
        for v in np.random.permutation(V):
            entry(D, d, Z, g, v, K, H, lp, lr, L, d, Z1); a = g[v]; b = a
            for k in range(K):
                score[k] = 0.
                for t in range(T): score[k] += soft(L[t, k], R[t], h)
            for k in range(K):
                if score[k] < score[b] - 1e-9: b = k
            put(D, d, Z, Z1, g, v, b, H); changed += b != a
        if it >= len(cool) and changed == 0: break
    return g


class Gated(Tasks):
    def __init__(self, X, Y, R): super().__init__(X, Y); self.R = R
    def gate(self, L): return np.array([soft(l, r, 1.) for l, r in zip(L, self.R)])
    def wires(self, n):
        same = np.arange(1 << n); return sorted((self.gate(self.loss(S, same, 1 << n)).sum(), S) for S in itertools.combinations(range(self.N), n))
    def table(self, S, K, rule='sum', starts=6, seed=0, view=None):
        D, _, lp = view or self.view(S); rng = np.random.default_rng([seed, 3]); best = (1e300, None)
        for i in range(starts):
            g = descend_gated(D, rng.integers(0, K, 1 << len(S)), K, self.H, lp, self.lr, self.R, COOL, 25, int(rng.integers(1 << 30))); x = self.gate(losses(D, g, K, self.H, lp, self.lr)).sum()
            if x < best[0]: best = (x, g.copy())
        return best

    def quick(self, seed, keep=4):
        """wires, size and table: every wire set scored with g = identity, the best few of every size learned with K = 4, the best two with every K, then single-wire moves for the best"""
        r = []
        for n in NS:
            for _, S in self.wires(n)[:keep]: x, g = self.table(S, 4, 'sum', 2, seed); r.append((x + lngth(n, 4, self.N), S, g, 4))
        r.sort(key=lambda x: x[0]); now = min([self.sizes(x[1], seed) for x in r[:2]] + r[:1], key=lambda x: x[0]); return self.move(now, seed)

    def sizes(self, S, seed, starts=6):
        view = self.view(S); return min(((lambda t: (t[0] + lngth(len(S), K, self.N), S, t[1], K))(self.table(S, K, 'sum', starts, seed + 1, view=view)) for K in KS), key=lambda x: x[0])

    def move(self, now, seed, few=6, rounds=4):
        """one wire replaced, added or taken away: the neighbours are scored with g = identity within their size, the best few of every size are learned"""
        for _ in range(rounds):
            A = set(now[1]); B = [i for i in range(self.N) if i not in A]; best = now
            for near in ([A - {i} | {j} for i in A for j in B], [A - {i} for i in A], [A | {j} for j in B]):
                near = [tuple(sorted(a)) for a in near if len(a) in NS]; near = sorted((self.gate(self.loss(S, np.arange(1 << len(S)), 1 << len(S))).sum(), S) for S in near)[:few if len(near) > 12 else 2]
                for _, S in near:
                    x, g = self.table(S, now[3], 'sum', 2, seed + 2); x += lngth(len(S), now[3], self.N)
                    if x < best[0] - 1e-6: best = (x, S, g, now[3])
            if best is now: return now
            now = min(best, self.sizes(best[1], seed), key=lambda x: x[0])
        return now

    def polish(self, h, seed, starts=3):
        """a slot after the others changed: from its own table without heat, and from new random ones"""
        S, g, K = h; D, _, lp = self.view(S); a = descend_gated(D, np.array(g), K, self.H, lp, self.lr, self.R, np.zeros(0), 25, seed); x = self.gate(losses(D, a, K, self.H, lp, self.lr)).sum(); y, b = self.table(S, K, 'sum', starts, seed); return S, (a if x <= y else b), K


def total(Lr, Ls, gs, N): return -np.logaddexp.reduce([-Lr] + [-l for l in Ls]).sum() + len(Lr) * math.log(len(Ls) + 1) + sum(lngth(len(S), K, N) for S, g, K in gs)


def slots(X, Y, Lr, most=6, seed=0, rounds=4, path=None):
    """path: a list. Then slots are added up to `most` whatever they cost, and every state is kept there; the first ones are the same as without it"""
    N = X.shape[1]; ts = Tasks(X, Y); gs, Ls, now, log = [], [], Lr.sum(), []
    while len(gs) < most:
        rest = lambda Ms, j: -np.logaddexp.reduce([-Lr] + [-m for i, m in enumerate(Ms) if i != j])
        G = Gated(X, Y, rest(Ls, -1)); first = [G.quick(seed + len(gs))[1:]]
        for S, g, K in gs:  # or a copy of one that is there, changed entry by entry; every task keeps the better of the two
            D, _, lp = G.view(S); first.append((S, descend_gated(D, np.array(g), K, G.H, lp, G.lr, G.R, np.zeros(0), 25, seed), K))
        best = None
        for h in first:
            hs, Ms = gs + [h], Ls + [ts.loss(*h)]; new = total(Lr, Ms, hs, N)
            for r in range(rounds if gs else 0):  # the others may now let go of what the new one explains
                before = new
                for j in range(len(hs)):
                    h = Gated(X, Y, rest(Ms, j)).polish(hs[j], seed + r, 2); hs2, Ms2 = hs[:j] + [h] + hs[j + 1:], Ms[:j] + [ts.loss(*h)] + Ms[j + 1:]; x = total(Lr, Ms2, hs2, N)
                    if x < new - 1e-6: hs, Ms, new = hs2, Ms2, x
                if new > before - 1e-6: break
            if best is None or new < best[0]: best = new, hs, Ms
        new, hs, Ms = best
        if gs and new < now + 40:  # and their wires and size, also when the new one does not quite pay yet
            for j in range(len(hs)):
                G = Gated(X, Y, rest(Ms, j)); S, g, K = hs[j]; _, *h = G.move(min((G.gate(Ms[j]).sum() + lngth(len(S), K, N), S, g, K), G.sizes(S, seed, 3), key=lambda x: x[0]), seed); hs2, Ms2 = hs[:j] + [tuple(h)] + hs[j + 1:], Ms[:j] + [ts.loss(*h)] + Ms[j + 1:]; x = total(Lr, Ms2, hs2, N)
                if x < new - 1e-6: hs, Ms, new = hs2, Ms2, x
        log.append(round(float(new), 1))
        if path is not None: path.append((float(new), hs, Ms))
        if new >= now and path is None: break
        gs, Ls, now = hs, Ms, new
    return now, gs, Ls, log


def world(kind, T, E, seed, N=12, noise=.1):
    """-> hidden functions, tasks as functions X -> clean answer, which hidden function each uses, a maker of new tasks"""
    n, k = (7, 2) if kind == 'wide7' else (8, 2) if kind == 'wide8' else (5, 2); w = World(seed, n, k); w2 = World(seed + 500000, 5, 2); alone = World(seed, 5, 2, nothing=True); rng = w.rng
    def new(i):
        if kind in ('more3', 'more4'):
            m = int(kind[-1])
            f = (w.S, w.g, tuple(rng.choice([i for i in range(N) if i not in w.S], m, False).tolist()), reader(rng, w.K, m)); return 0, lambda X: w.clean(f, X)
        if kind == 'twice':
            S2 = tuple(rng.permutation(N)[:n].tolist())
            while True:
                F = rng.integers(0, 2, (w.K, w.K))
                if (F != F[:1]).any() and (F != F[:, :1]).any(): break
            return 0, lambda X: F[w.g[column(X, w.S)], w.g[column(X, S2)]]
        if kind == 'mixed' and i % 2: f = alone.make(); return -1, lambda X: alone.clean(f, X)
        if kind == 'two' and i % 2: f = w2.make(); return 1, lambda X: w2.clean(f, X)
        if kind == 'nothing': f = alone.make(); return -1, lambda X: alone.clean(f, X)
        f = w.make(); return 0, lambda X: w.clean(f, X)
    return [w] + ([w2] if kind == 'two' else []), new, rng


def run(kind, T, E, seed, one=True):
    ws, new, rng = world(kind, T, E, seed); fs = [new(i) for i in range(T)]; use = np.array([u for u, _ in fs]); X = rng.integers(0, 2, (T, 12, E)); clean = np.array([f(x) for (_, f), x in zip(fs, X)]); Y = clean ^ (rng.random((T, E)) < .1)
    q = rng.integers(0, 2, (T, 12, 2000)); yq = np.array([f(x) for (_, f), x in zip(fs, q)]); err = lambda p, y: float(((p > .5) != (y == 1)).mean()); R = dict(kind=kind, T=T, E=E, seed=seed); t0 = time.time()
    rw = [raw(X[t], Y[t], q[t]) for t in range(T)]; Lr = np.array([x for x, _ in rw]); R['none'] = dict(nats=Lr.sum(), used=[err(p, y) for (_, p), y in zip(rw, yq)])
    def judge(gs, Ls):
        """tasks used, by the mixture; and the found functions against the hidden ones"""
        ps = np.array([[rw[t][1] for t in range(T)]] + [[through_g(X[t], Y[t], S, g, K, q[t])[1] for t in range(T)] for S, g, K in gs]); A = np.array([-Lr] + [-l for l in Ls]); W = np.exp(A - A.max(0)); W /= W.sum(0); p = (W[:, :, None] * ps).sum(0); e = np.array([err(a, b) for a, b in zip(p, yq)])
        d = dict(wires=[S for S, _, _ in gs], K=[K for _, _, K in gs], right=[[compare(S, g, w.S, w.g) for w in ws] for S, g, K in gs], uses=W.argmax(0) - 1, error_users=e[use >= 0].mean(), error_others=e[use < 0].mean() if (use < 0).any() else None)
        n0 = np.random.default_rng([seed, 4]); r = []  # new tasks with 64 examples, same mixture
        for i in range(20):
            u, f = fresh[i]; x = fx[i]; y = fy[i]; L0, p0 = raw(x, y, fq[i]); a, b = [-L0], [p0]
            for S, g, K in gs: l, p = through_g(x, y, S, g, K, fq[i]); a.append(-l); b.append(p)
            w = np.exp(np.array(a) - max(a)); r.append(err((w / w.sum()) @ np.array(b), f(fq[i])))
        d['new64'] = np.mean(r); return d
    fresh = [new(0 if kind == 'mixed' else i) for i in range(20)]; fx = rng.integers(0, 2, (20, 12, 64)); fy = np.array([f(x) for (_, f), x in zip(fresh, fx)]) ^ (rng.random((20, 64)) < .1); fq = rng.integers(0, 2, (20, 12, 2000))
    R['true'] = judge([(w.S, w.g, w.K) for w in ws], [Tasks(X, Y).loss(w.S, w.g, w.K) for w in ws]); R['none']['new64'] = np.mean([err(raw(x, y, z)[1], f(z)) for x, y, z, (_, f) in zip(fx, fy, fq, fresh)]); R['use'] = use
    if one:  # the learner of the scored test, unchanged
        ts = Tasks(X, Y); x, S, g, K = ts.learn(seed=seed); L = ts.loss(S, g, K); R['plain'] = dict(nats=x, helped=L < Lr, **judge([(S, g, K)], [L])); R['plain_seconds'] = round(time.time() - t0, 1)
    t1 = time.time(); x, gs, Ls, log = slots(X, Y, Lr, seed=seed) if kind in ('mixed', 'two', 'nothing', 'shared') else (None, None, None, None)
    if log: R['slots'] = dict(nats=x, log=log, **judge(gs, Ls)); R['slots_seconds'] = round(time.time() - t1, 1)
    return R


if __name__ == '__main__' and sys.argv[1] == 'run':
    print(json.dumps(run(sys.argv[2], *map(int, sys.argv[3:6])), default=lambda x: x.tolist() if hasattr(x, 'tolist') else x), flush=True)
elif __name__ == '__main__':  # the gated descent never increases the exact mixture; one gated change against the definition
    rng = np.random.default_rng(3); X, Y = rng.integers(0, 2, (4, 7, 50)), rng.integers(0, 2, (4, 50)); R = rng.uniform(30, 40, 4); G = Gated(X, Y, R); g = rng.integers(0, 4, 16); S = (0, 2, 3, 5); L = G.loss(S, g, 4)
    assert abs(G.gate(L).sum() + np.log(np.exp(-L) + np.exp(-R)).sum()) < 1e-9; D, _, lp = G.view(S); a = descend_gated(D, g.copy(), 4, G.H, lp, G.lr, R, np.zeros(0), 25, 1); x = G.gate(G.loss(S, a, 4)).sum(); assert x <= G.gate(L).sum() + 1e-9
    assert all(G.gate(G.loss(S, np.where(np.arange(16) == v, b, a), 4)).sum() >= x - 1e-8 for v in range(16) for b in range(4)); print('ok')
