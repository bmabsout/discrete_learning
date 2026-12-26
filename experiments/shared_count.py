"""
How many shared functions are there, and who uses which? J hidden functions (0 to 3), 6 of the 24 tasks use none of them, the others are spread evenly over the J.
KIND: far (own wires and tables) | rowsD (two functions on the same wires whose tables differ in D of 32 entries) | overlap (two functions with 4 of 5 wires in common, own tables)
Three learners on one path (functions are added one after the other, up to 5):
  priced: stops when the total nats, with the length of every function, no longer fall | told: stops at the true number | unpriced: takes all 5
  python shared_count.py KIND J E world
"""
import json, sys, time
from scipy.optimize import linear_sum_assignment as lsa
from shared_slots import *
MOST = 5


def hidden(kind, J, seed):
    ws = [World(seed + 500000 * j, 5, 2) for j in range(J)]; rng = np.random.default_rng([seed, 55])
    if kind.startswith('rows'):
        a = ws[0]; b = ws[1]; b.S = a.S; b.g = a.g.copy(); at = rng.permutation(32)[:int(kind[4:])]; b.g[at] = (b.g[at] + rng.integers(1, 4, len(at))) % 4
    if kind == 'overlap': b = ws[1]; keep = list(rng.choice(ws[0].S, 4, False)); b.S = tuple(sorted(int(x) for x in keep + [rng.choice([i for i in range(12) if i not in ws[0].S])]))
    return ws


def run(kind, J, E, seed, T=24, none=6):
    ws = hidden(kind, J, seed); alone = World(seed + 7000000, 5, 2, nothing=True); rng = np.random.default_rng([seed, J, 88]); none = T if J == 0 else none; label = lambda: rng.permutation(np.array([-1] * none + [i % J for i in range(T - none)] if J else [-1] * T))
    def draw(E):
        use = label(); fs = [(ws[u] if u >= 0 else alone) for u in use]; fs = [(w, w.make()) for w in fs]; X = rng.integers(0, 2, (T, 12, E)); Y = np.array([w.clean(f, x) for (w, f), x in zip(fs, X)]) ^ (rng.random((T, E)) < .1); q = rng.integers(0, 2, (T, 12, 2000))
        rw = [raw(X[t], Y[t], q[t]) for t in range(T)]; return use, X, Y, q, np.array([w.clean(f, x) for (w, f), x in zip(fs, q)]), np.array([a for a, _ in rw]), np.array([p for _, p in rw])
    old, new = draw(E), draw(64); use, X, Y, Lr = old[0], old[1], old[2], old[5]; t0 = time.time(); path = []; slots(X, Y, Lr, most=MOST, seed=seed, path=path); sec = time.time() - t0; path = [(float(Lr.sum()), [], [])] + path
    def judge(gs, name=None):
        r = {}
        for part, (use, X, Y, q, yq, L0, p0) in (('', old), ('new_', new)):
            two = [[through_g(X[t], Y[t], S, g, K, q[t]) for t in range(T)] for S, g, K in gs]; A = np.array([-L0] + [[-l for l, _ in a] for a in two]); got = A.argmax(0) - 1; W = np.exp(A - A.max(0)); W /= W.sum(0); e = (((W[:, :, None] * np.array([p0] + [[p for _, p in a] for a in two])).sum(0) > .5) != (yq == 1)).mean(1)
            if name is None:
                name = {-1: -1, **{i: 100 + i for i in range(len(gs))}}
                if gs and J: name.update({int(i): int(j) for i, j in zip(*lsa(-np.array([[((got == i) & (use == j)).sum() for j in range(J)] for i in range(len(gs))])))})
            now = np.array([name[int(g)] for g in got]); r[part + 'assigned'] = int((now == use).sum()); r[part + 'users'] = float(e[use >= 0].mean()) if J else None; r[part + 'others'] = float(e[use < 0].mean())
            if not part: r['got'] = now.tolist()
        c = np.array([[compare(S, g, w.S, w.g)[0] for w in ws] for S, g, K in gs]).reshape(len(gs), J); r['number'] = len(gs); r['exact'] = int(c.any(0).sum()) if len(gs) else 0; r['idle'] = int(sum((np.array(r['got']) == name[i]).sum() == 0 for i in range(len(gs)))); return r
    stop = next((i for i in range(len(path) - 1) if path[i + 1][0] >= path[i][0]), len(path) - 1); true = [(w.S, w.g, w.K) for w in ws]
    R = dict(kind=kind, J=J, E=E, world=seed, use=use.tolist(), path=[round(a, 1) for a, _, _ in path], priced_nats=path[stop][0], true_nats=float(total(Lr, [Tasks(X, Y).loss(*g) for g in true], true, 12)), no_g=judge([]), priced=judge(path[stop][1]), told=judge(path[J][1]), unpriced=judge(path[-1][1]), true=judge(true), seconds=round(sec, 1)); return R


if __name__ == '__main__': print(json.dumps(run(sys.argv[1], *map(int, sys.argv[2:]))), flush=True)
