"""
Stage 2: the shared circuit takes the task's own function as its argument. y = H(g_t)(items): H reads z = g_t(item) item after item with a state (a fold) and answers once, after the last item, with label noise.

H: Q states, next[q, z], answer[q], start in state 0. g_t: any table from an item of 3 bits to one bit; all 256 are summed out exactly, as is the noise rate (uniform on RATES):
   P(Y_t | H) = mean over g, mean over r, of prod over examples (q if H(g)(x) is y, else r).
An example under a table g is a word of bits; per task the signed count of answers is kept for every (g, word), so a changed H costs one product with its answers on all words. Exact.
Loss = - sum_t ln P(Y_t | H) + length(H), length(H) = 2 Q ln Q + Q ln 2 + ln(number of choices of Q). z and not z are the same H: all g_t are allowed.

  python shared_fold.py check | run seed=7 Q=3 T=20 E=30
"""
import itertools, json, math, sys, time
import numpy as np
from numba import njit
from shared_function import RATES, tables

P, LMAX, QS = 3, 6, (1, 2, 3, 4, 5, 6)
G = ((np.arange(1 << (1 << P))[:, None] >> np.arange(1 << P)) & 1).astype(np.int64)  # G[g, item]


@njit(cache=True)
def count(X, n, Y, G):
    """X: (T, E, L) items, n: lengths -> C[t, g, word] = right minus wrong if the answer 1 is given there. A word is written with a leading 1"""
    T, E, L = X.shape; C = np.zeros((T, len(G), 2 << L), np.float32)
    for t in range(T):
        for g in range(len(G)):
            for e in range(E):
                w = 1
                for i in range(n[t, e]): w = 2 * w | G[g, X[t, e, i]]
                C[t, g, w] += 2 * Y[t, e] - 1
    return C


@njit(cache=True)
def answers(nx, an, size):
    """+1 or -1 for every word"""
    q = np.zeros(size, np.int64); r = np.zeros(size, np.float32)
    for w in range(1, size):
        if w > 1: q[w] = nx[q[w >> 1], w & 1]
        r[w] = 2 * an[q[w]] - 1
    return r


def task_losses(C, E, nx, an):
    """d = right - wrong for every g: P(Y | g, r) = (r q)^(E/2) (q / r)^(d/2)"""
    d = C @ answers(nx, an, C.shape[2]); b = np.log((1 - RATES) / RATES); x = d[:, :, None] * b / 2 + E / 2 * np.log(RATES * (1 - RATES)); m = x.max((1, 2))
    return -(m + np.log(np.exp(x - m[:, None, None]).mean((1, 2))))


def lngth(Q): return 2 * Q * math.log(Q) + Q * math.log(2) + math.log(len(QS))


def descend(C, E, Q, rng, sweeps=30, judge=lambda new, old: new.sum() - old.sum()):
    """every entry in turn takes the value with the best exact change, summed over the tasks"""
    nx, an = rng.integers(0, Q, (Q, 2)), rng.integers(0, 2, Q); now = task_losses(C, E, nx, an)
    for _ in range(sweeps):
        same = True
        for i in rng.permutation(3 * Q):
            A, at, size = (nx, divmod(i, 2), Q) if i < 2 * Q else (an, (i - 2 * Q,), 2); a = A[at]; best = (-1e-6, a, now)
            for b in range(size):
                if b != a:
                    A[at] = b; x = task_losses(C, E, nx, an); s = judge(x, now)
                    if s < best[0]: best = (s, b, x)
            A[at] = best[1]; now = best[2]; same &= best[1] == a
        if same: break
    return now.sum(), nx, an


def learn(X, n, Y, starts=20, seed=0, qs=QS):
    C = count(X, n, Y, G); E = X.shape[1]; rng = np.random.default_rng([seed, 9]); r = []
    for Q in qs:
        for _ in range(1 if Q == 1 else starts): x, nx, an = descend(C, E, Q, rng); r.append((float(x + lngth(Q)), nx.copy(), an.copy()))
    x, nx, an = min(r, key=lambda x: x[0]); m = shape(nx, an)  # states that do nothing are taken away: the same answers, a shorter machine
    return (x - lngth(len(an)) + lngth(len(m)), np.array([a[:2] for a in m]), np.array([a[2] for a in m])) if len(m) < len(an) else (x, nx, an)


def shape(nx, an, flip=0):
    """the smallest machine that answers the same, in a fixed order of states. Equal results <=> equal answers to all words of every length"""
    Q = len(an); seen = [0]
    for q in seen:
        for z in (0, 1):
            if nx[q][z ^ flip] not in seen: seen.append(int(nx[q][z ^ flip]))
    c = {q: int(an[q]) for q in seen}
    for _ in range(Q):
        k = {q: (c[q], c[nx[q][0]], c[nx[q][1]]) for q in seen}; ids = {v: i for i, v in enumerate(sorted(set(k.values())))}; c = {q: ids[k[q]] for q in seen}
    rep = {}
    for q in seen: rep.setdefault(c[q], q)
    order = [c[0]]
    for a in order:
        for z in (0, 1):
            b = c[nx[rep[a]][z ^ flip]]
            if b not in order: order.append(b)
    return tuple((order.index(c[nx[rep[a]][flip]]), order.index(c[nx[rep[a]][1 ^ flip]]), int(an[rep[a]])) for a in order)


def same(a, b): return shape(*a) in (shape(*b), shape(*b, 1))


def hidden_machine(rng, Q):
    """Q states that all matter, each reachable from every other, so that long inputs stay open"""
    while True:
        nx, an = rng.integers(0, Q, (Q, 2)), rng.integers(0, 2, Q)
        if len(shape(nx, an)) < Q: continue
        R = np.eye(Q, dtype=int)
        for _ in range(Q): R = ((R + R @ np.array([[(nx[a] == b).any() for b in range(Q)] for a in range(Q)]).astype(int)) > 0).astype(int)
        if R.all() and shape(nx, an) != shape(nx, an, 1) or Q == 1: return nx, an


def hidden_g(rng):
    while True:
        g = rng.integers(0, 2, 1 << P)
        if 2 <= g.sum() <= 6: return g


def fold(H, z, n):
    """z: (E, L) bits"""
    nx, an = H; q = np.zeros(len(z), np.int64)
    for i in range(z.shape[1]): q = np.where(i < n, nx[q, z[:, i]], q)
    return an[q]


@njit(cache=True)
def folds(nx, an, X, n, G, w):
    """sum over g of w[g] * answer, for every row; and with w empty the answers themselves"""
    r = np.zeros((len(G) if len(w) == 0 else 1, len(X)))
    for g in range(len(G)):
        if len(w) and w[g] == 0: continue
        for e in range(len(X)):
            q = 0
            for i in range(n[e]): q = nx[q, G[g, X[e, i]]]
            if len(w): r[0, e] += w[g] * an[q]
            else: r[g, e] = an[q]
    return r


def predict(H, X, n, Y, Xn, nn):
    """answers to new inputs, averaged over all g and noise rates with their exact weights"""
    nx, an = np.asarray(H[0], np.int64), np.asarray(H[1], np.int64); d = (2 * (folds(nx, an, X, n, G, np.zeros(0)) == Y) - 1).sum(1)
    x = d[:, None] * np.log((1 - RATES) / RATES) / 2 + len(Y) / 2 * np.log(RATES * (1 - RATES)); w = np.exp(x - x.max()); w /= w.sum()
    w[w.sum(1) < 1e-6] = 0; w /= w.sum(); return folds(nx, an, Xn, nn, G, w @ (1 - 2 * RATES))[0] + (w @ RATES).sum()


SIZES, LONG = (4, 8, 16, 32, 64, 128), 40


def draw(rng, H, g, E, lo, hi, noise=.1):
    n = rng.integers(lo, hi + 1, E); X = rng.integers(0, 1 << P, (E, hi)); return X, n, fold(H, g[X], n) ^ (rng.random(E) < noise)


def experiment(seed, Q, T, E, nothing=0, new=20, own=6, M=1500):
    rng = np.random.default_rng([seed, Q, 31]); H = hidden_machine(rng, Q); t0 = time.time(); R = dict(seed=seed, Q=Q, T=T, E=E, nothing=nothing)
    Hs = [hidden_machine(rng, Q) if nothing else H for _ in range(T)]; gs = [hidden_g(rng) for _ in range(T)]; d = [draw(rng, h, g, E, 1, LMAX) for h, g in zip(Hs, gs)]; X, n, Y = (np.array(a) for a in zip(*d))
    total, *L = learn(X, n, Y, seed=seed); C = count(X, n, Y, G); R['seconds'] = round(time.time() - t0, 1)
    R['found'] = dict(next=L[0].tolist(), answer=L[1].tolist(), total=total); R['true'] = dict(next=H[0].tolist(), answer=H[1].tolist()); true = float(task_losses(C, E, *H).sum() + lngth(Q)); R['true_total'] = None if nothing else true
    one = [learn(X[i:i + 1], n[i:i + 1], Y[i:i + 1], seed=seed) for i in range(min(own, T))]
    def err(H, i, long):
        r = np.random.default_rng([seed, i, long]); x, m, y = draw(r, Hs[i], gs[i], M, *((LONG, LONG) if long else (1, LMAX)), 0); return float(((predict(H, *d[i], x, m) > .5) != y).mean())
    R['used'] = dict(shared=np.mean([err(L, i, 0) for i in range(T)]), shared_long=np.mean([err(L, i, 1) for i in range(T)])); R['own'] = dict(own=np.mean([err(o[1:], i, 0) for i, o in enumerate(one)]), own_long=np.mean([err(o[1:], i, 1) for i, o in enumerate(one)]),
        shared=np.mean([err(L, i, 0) for i in range(len(one))]), shared_long=np.mean([err(L, i, 1) for i in range(len(one))]))
    R['nats'] = dict(shared=total, own_first=sum(o[0] for o in one), shared_first=float(task_losses(C, E, *L)[:len(one)].sum()), coin=T * E * math.log(2))
    if nothing: R['nats']['own_all'] = sum(learn(X[i:i + 1], n[i:i + 1], Y[i:i + 1], seed=seed)[0] for i in range(T)); return R
    R['right'] = same(L, H)
    x, m, y = draw(rng, H, gs[0], T * E, 1, LMAX); big = learn(x[None], m[None], y[None], seed=seed); R['one_task_right'] = same(one[0][1:], H); R['one_task_same_total_right'] = same(big[1:], H)
    ways = dict(learned=L, true=H, one_task=one[0][1:], one_task_same_total=big[1:], random=hidden_machine(np.random.default_rng([seed, 8]), Q)); out = {w + s: np.zeros((new, len(SIZES))) for w in [*ways, 'nothing_given'] for s in ('', '_long')}
    for t in range(new):
        g = hidden_g(rng); a = draw(rng, H, g, max(SIZES), 1, LMAX); tests = {'': draw(rng, H, g, M, 1, LMAX, 0), '_long': draw(rng, H, g, M, LONG, LONG, 0)}
        for j, e in enumerate(SIZES):
            b = [q[:e] for q in a]; W = dict(ways)
            if t < 6: W['nothing_given'] = learn(*(q[None] for q in b), starts=8, seed=seed)[1:]
            for w, h in W.items():
                for s, (x, m, y) in tests.items(): out[w + s][t, j] = ((predict(h, *b, x, m) > .5) != y).mean()
    R['new'] = {w: (x[:6] if 'nothing' in w else x).mean(0).round(4).tolist() for w, x in out.items()}; R['all_seconds'] = round(time.time() - t0, 1)
    return R


def check():
    rng = np.random.default_rng(2); worst = 0.
    for _ in range(6):  # against the definition: every g, every example, every rate
        Q = int(rng.integers(2, 5)); H = rng.integers(0, Q, (Q, 2)), rng.integers(0, 2, Q); X, n, Y = draw(rng, hidden_machine(rng, Q), hidden_g(rng), 25, 1, LMAX); p = 0.
        for g in G:
            bad = 0
            for x, m, y in zip(X, n, Y):
                q = 0
                for i in x[:m]: q = H[0][q][g[i]]
                bad += H[1][q] != y
            p += np.mean(RATES ** bad * (1 - RATES) ** (25 - bad)) / len(G)
        worst = max(worst, abs(-math.log(p) - task_losses(count(X[None], n[None], Y[None], G), 25, *H)[0]))
    print('largest difference', worst); assert worst < 1e-4
    X, n, Y = draw(rng, hidden_machine(rng, 2), hidden_g(rng), 60, 1, LMAX); C = count(X[None], n[None], Y[None], G)  # descent against every machine of two states
    e = min(task_losses(C, 60, np.array(q[:4]).reshape(2, 2), np.array(q[4:]))[0] for q in itertools.product((0, 1), repeat=6)); print('best of all 2-state machines', e, 'descent', min(descend(C, 60, 2, rng)[0] for _ in range(20)))
    for Q in (2, 3, 4):  # 'same' against all words up to length 9
        for _ in range(60):
            a, b = [(rng.integers(0, Q, (Q, 2)), rng.integers(0, 2, Q)) for _ in range(2)]; A, B, F = (answers(*m, 1024)[1:] for m in (a, b, (b[0][:, ::-1].copy(), b[1]))); assert same(a, b) == ((A == B).all() or (A == F).all())


if __name__ == '__main__':
    if sys.argv[1] == 'check': check()
    else: print(json.dumps(experiment(**{k: int(v) for k, v in (x.split('=') for x in sys.argv[2:])}), default=lambda x: x.item() if hasattr(x, 'item') else x.tolist()), flush=True)
