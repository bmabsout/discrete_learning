"""
One hidden function g shared by many tasks, never labelled. Task t answers y = F_t(g(u), others) with label noise.

g is a table: wires S (n of the N input bits), symbol[v] in 0..K-1 for each of the 2^n inputs. A reader of task t is any table over (symbol, up to two bits g does not read)
and one rate of label noise. Everything of the reader is summed out exactly: all its tables (each 2^-cells), its bits (size uniform, then the bits uniform), its noise (uniform on RATES).
With d = ones - zeros among the examples of a cell, the sum over the two values of the cell is (r q)^(n/2) cosh(b d / 2), b = ln(q / r), q = 1 - r, so
   P(Y_t | g) = mean over bits s, mean over r, of (r q)^(E/2) prod over cells cosh(b d / 2).
The loss of g is - sum_t ln P(Y_t | g) + length(g), length(g) = 2^n ln K + ln C(N, n) + ln(choices of n and K). A change of one entry of g moves the examples of one v from one symbol to another.

  python shared_function.py check
"""
import itertools, math, sys, time
import numpy as np
from numba import njit

RATES = np.array([.005, .01, .02, .04, .06, .08, .1, .13, .16, .2, .25, .3, .4, .5])
NS, KS, MOST = (3, 4, 5, 6), (2, 4, 8), 2


def tables(E):
    b = np.log((1 - RATES) / RATES); d = np.arange(E + 1)[:, None]
    H = d * b / 2 + np.log1p(np.exp(-d * b)) - math.log(2)          # ln cosh(b d / 2), without overflow
    return H, E / 2 * np.log(RATES * (1 - RATES)) - math.log(len(RATES))


def others(N, S, most=MOST):
    """the bits a reader may read besides g, and ln of their prior"""
    rest = [i for i in range(N) if i not in S]; most = min(most, len(rest)); r, p = [], []
    for m in range(most + 1):
        for c in itertools.combinations(rest, m): r.append(tuple(c) + (-1,) * (MOST - m)); p.append(-math.log(most + 1) - math.log(math.comb(len(rest), m)))
    return np.array(r).reshape(len(r), MOST), np.array(p)


def column(X, S):
    """X: (N, E) bits -> the number read on the wires S"""
    v = np.zeros(X.shape[1], np.int64)
    for j, i in enumerate(S): v |= X[i].astype(np.int64) << j
    return v


@njit(cache=True)
def differences(v, X, Y, sub, V):
    """v: (T, E), X: (T, N, E), Y: (T, E) -> d[t, s, v, c]"""
    T, E = v.shape; D = np.zeros((T, len(sub), V, 1 << sub.shape[1]), np.int32)
    for t in range(T):
        for s in range(len(sub)):
            for e in range(E):
                c = 0
                for j in range(sub.shape[1]):
                    if sub[s, j] >= 0: c |= X[t, sub[s, j], e] << j
                D[t, s, v[t, e], c] += 2 * Y[t, e] - 1
    return D


@njit(cache=True)
def gather(D, g, K):
    d = np.zeros((D.shape[0], D.shape[1], K, D.shape[3]), np.int32)
    for t in range(D.shape[0]):
        for s in range(D.shape[1]):
            for v in range(D.shape[2]):
                for c in range(D.shape[3]): d[t, s, g[v], c] += D[t, s, v, c]
    return d


@njit(cache=True)
def sums(d, H):
    Z = np.zeros((d.shape[0], d.shape[1], H.shape[1]))
    for t in range(d.shape[0]):
        for s in range(d.shape[1]):
            for a in range(d.shape[2]):
                for c in range(d.shape[3]):
                    x = abs(d[t, s, a, c])
                    if x:
                        for r in range(H.shape[1]): Z[t, s, r] += H[x, r]
    return Z


@njit(cache=True)
def minus_ln(Z, lp, lr):
    """-ln sum over s, r of exp(Z + lp + lr)"""
    m = -1e300
    for s in range(Z.shape[0]):
        for r in range(Z.shape[1]): m = max(m, Z[s, r] + lp[s] + lr[r])
    w = 0.
    for s in range(Z.shape[0]):
        for r in range(Z.shape[1]):
            x = Z[s, r] + lp[s] + lr[r] - m
            if x > -40: w += math.exp(x)
    return -m - math.log(w)


@njit(cache=True)
def losses(D, g, K, H, lp, lr):
    Z = sums(gather(D, g, K), H); r = np.zeros(len(Z))
    for t in range(len(Z)): r[t] = minus_ln(Z[t], lp, lr)
    return r


@njit(cache=True)
def entry(D, d, Z, g, v, K, H, lp, lr, L, d1, Z1):
    """L[t, b] = the exact loss of task t if g[v] were b. Leaves v taken out of d and Z (d1, Z1 hold the counts and sums without it)"""
    T, S, _, C = D.shape; R = H.shape[1]; a = g[v]; W = np.zeros((S, R))
    for t in range(T):
        for s in range(S):
            for r in range(R): Z1[t, s, r] = Z[t, s, r]
            for c in range(C):
                x = D[t, s, v, c]
                if x:
                    p, q = abs(d[t, s, a, c]), abs(d[t, s, a, c] - x); d[t, s, a, c] -= x
                    for r in range(R): Z1[t, s, r] += H[q, r] - H[p, r]
        for b in range(K):
            W[:] = Z1[t]
            for s in range(S):
                for c in range(C):
                    x = D[t, s, v, c]
                    if x:
                        p, q = abs(d[t, s, b, c]), abs(d[t, s, b, c] + x)
                        for r in range(R): W[s, r] += H[q, r] - H[p, r]
            L[t, b] = minus_ln(W, lp, lr)


@njit(cache=True)
def put(D, d, Z, Z1, g, v, b, H):
    T, S, _, C = D.shape; g[v] = b
    for t in range(T):
        for s in range(S):
            for r in range(H.shape[1]): Z[t, s, r] = Z1[t, s, r]
            for c in range(C):
                x = D[t, s, v, c]
                if x:
                    p, q = abs(d[t, s, b, c]), abs(d[t, s, b, c] + x); d[t, s, b, c] += x
                    for r in range(H.shape[1]): Z[t, s, r] += H[q, r] - H[p, r]


@njit(cache=True)
def descend(D, g, K, H, lp, lr, rule, heats, sweeps, half, seed):
    """rule 0: sum over tasks; 1: number helped minus number hurt; 2: best on one half of the tasks, kept if it also helps on the other half (halves change places every sweep).
    heats: one sweep each, entries drawn with exp(-change / heat) (rule 0 only); then sweeps without heat until nothing changes"""
    np.random.seed(seed); T, _, V, _ = D.shape; d = gather(D, g, K); Z = sums(d, H); Z1 = Z.copy(); L = np.zeros((T, K)); tried = 0; quiet = 0; score = np.zeros(K)
    for it in range(len(heats) + sweeps):
        changed = 0
        for v in np.random.permutation(V):
            entry(D, d, Z, g, v, K, H, lp, lr, L, d, Z1); a = g[v]; b = a; tried += K - 1
            if rule == 0:
                for k in range(K): score[k] = L[:, k].sum()
                if it < len(heats):
                    m = 1e300
                    for k in range(K):
                        x = score[k] / heats[it] + math.log(-math.log(np.random.random() + 1e-300) + 1e-300)
                        if x < m: m = x; b = k
                else:
                    for k in range(K):
                        if score[k] < score[b] - 1e-9: b = k
            elif rule == 1:
                m = 0
                for k in range(K):
                    n = 0
                    for t in range(T): n += L[t, k] < L[t, a] - 1e-9
                    for t in range(T): n -= L[t, k] > L[t, a] + 1e-9
                    if n > m: m = n; b = k
            else:
                for k in range(K):
                    x = y = 0.
                    for t in range(T):
                        if half[t] == it % 2: x += L[t, k] - L[t, b]
                    if x < -1e-9: b = k
                y = 0.
                for t in range(T):
                    if half[t] != it % 2: y += L[t, b] - L[t, a]
                if y > -1e-9: b = a
            put(D, d, Z, Z1, g, v, b, H); changed += b != a
        if it >= len(heats):
            quiet = quiet + 1 if changed == 0 else 0
            if quiet > (rule == 2): break
    return g, tried


def lngth(n, K, N): return (1 << n) * math.log(K) + math.log(math.comb(N, n)) + math.log(len(NS) * len(KS))


class Tasks:
    def __init__(self, X, Y):
        """X: (T, N, E), Y: (T, E)"""
        self.X, self.Y = X.astype(np.int64), Y.astype(np.int64); self.T, self.N, self.E = X.shape; self.H, self.lr = tables(self.E)

    def view(self, S):
        sub, lp = others(self.N, S); v = np.array([column(x, S) for x in self.X])
        return differences(v, self.X, self.Y, sub, 1 << len(S)), sub, lp

    def loss(self, S, g, K):
        D, _, lp = self.view(S); return losses(D, np.asarray(g, np.int64), K, self.H, lp, self.lr)

    def table(self, S, K, rule='sum', starts=6, seed=0, heats=(), sweeps=25, view=None):
        D, _, lp = view or self.view(S); rng = np.random.default_rng([seed, 3]); best = (1e300, None); half = np.zeros(self.T, np.int64); half[rng.permutation(self.T)[:self.T // 2]] = 1
        for i in range(starts):
            g, _ = descend(D, rng.integers(0, K, 1 << len(S)), K, self.H, lp, self.lr, ('sum', 'votes', 'half').index(rule), np.array(heats, float), sweeps, half, int(rng.integers(1 << 30)))
            x = losses(D, g, K, self.H, lp, self.lr).sum()
            if x < best[0]: best = (x, g.copy())
        return best

    def wires(self, n):
        """every set of n wires, judged with a g that passes on all its inputs"""
        r = []; same = np.arange(1 << n)
        for S in itertools.combinations(range(self.N), n): r.append((self.loss(S, same, 1 << n).sum(), S))
        return sorted(r)

    def learn(self, S=None, ns=NS, Ks=KS, rule='sum', keep=8, again=4, seed=0):
        """the best shared g: total nats, wires, table, K. S given: the wires are told. Two starts for every wire set kept and every K, then ten for the best four"""
        r = []
        for n in ([len(S)] if S else ns):
            for S1 in ([S] if S else [s for _, s in self.wires(n)[:keep]]):
                view = self.view(S1)
                for K in Ks: x, g = self.table(S1, K, rule, 2, seed, view=view); r.append((x + lngth(n, K, self.N), S1, g, K))
        r.sort(key=lambda x: x[0])
        for _, S1, _, K in r[:again]: x, g = self.table(S1, K, rule, 10, seed + 1); r.append((x + lngth(len(S1), K, self.N), S1, g, K))
        r.sort(key=lambda x: x[0]); return r[0] if S else self.rewire(r, ns, rule, seed)

    def rewire(self, r, ns, rule, seed, climbs=2, rounds=6):
        """from the best results with different wires: one wire replaced, added or taken away, the table learned anew from two random starts; the best goes on while it gains"""
        seen, starts, out = {x[1] for x in r[:1]}, [r[0]], [r[0]]
        for x in r:
            if len(starts) < climbs and x[1] not in seen: seen.add(x[1]); starts.append(x)
        tried = set()
        for now in starts:
            for _ in range(rounds):
                A = set(now[1]); B = [i for i in range(self.N) if i not in A]; near = [A - {i} | {j} for i in A for j in B] + [A - {i} for i in A] + [A | {j} for j in B]; best = now
                for S1 in {tuple(sorted(a)) for a in near if len(a) in ns}:
                    if (S1, now[3]) in tried: continue
                    tried.add((S1, now[3])); x, g = self.table(S1, now[3], rule, 2, seed + 2); x += lngth(len(S1), now[3], self.N)
                    if x < best[0] - 1e-6: best = (x, S1, g, now[3])
                if best is now: break
                for K in KS: x, g = self.table(best[1], K, rule, 10, seed + 3); x += lngth(len(best[1]), K, self.N); best = min(best, (x, best[1], g, K), key=lambda x: x[0])
                now = best
            out.append(now)
        return min(out, key=lambda x: x[0])


# ---- prediction, with everything about the reader averaged

def predict(X, Y, keys, lp, Xkeys):
    """keys: function s -> cells of the examples and of new inputs is given as two arrays (S, E) and (S, M)"""
    E = len(Y); H, lr = tables(E); b = np.log((1 - RATES) / RATES); y = 2 * Y.astype(np.int64) - 1; n = int(max(keys.max(), Xkeys.max())) + 1
    Z = np.zeros((len(lp), len(RATES))); ds = []
    for s, k in enumerate(keys):
        d = np.bincount(k, y, n).astype(np.int64); Z[s] = H[np.abs(d[d != 0])].sum(0) + lp[s] + lr; ds.append(d)
    m = Z.max(); w = np.exp(Z - m); L = -m - math.log(w.sum()); w /= w.sum(); p = np.zeros(Xkeys.shape[1])
    for s in np.nonzero(w.sum(1) > 1e-5)[0]:
        t = 1 / (1 + np.exp(-np.clip(ds[s][:, None] * b, -60, 60))); q = (t * (1 - RATES) + (1 - t) * RATES) @ w[s]
        p += q[Xkeys[s]]
    return L, p / w.sum(1)[w.sum(1) > 1e-5].sum()


def through_g(X, Y, S, g, K, Xn):
    sub, lp = others(len(X), S); g = np.asarray(g)
    f = lambda X: np.array([g[column(X, S)] + K * column(X, [i for i in s if i >= 0]) for s in sub])
    return predict(X, Y, f(X), lp, f(Xn))


@njit(cache=True)
def raw_core(X, y, Xn, subs, lp, H, lr, rates):
    """X: (N, E), subs: (S, most) with -1 at the end"""
    S, E, R, M = len(subs), X.shape[1], len(rates), Xn.shape[1]; Z = np.zeros((S, R)); key = np.zeros(E, np.int64); d = np.zeros(1 << subs.shape[1], np.int64)
    tab, val = np.zeros((2 * E + 1, R)), np.zeros(2 * E + 1)
    for x in range(-E, E + 1):
        for r in range(R):
            t = 1 / (1 + math.exp(min(700., -x * math.log((1 - rates[r]) / rates[r])))); tab[x + E, r] = t * (1 - rates[r]) + (1 - t) * rates[r]
    for full in (0, 1):
        if full:
            m = Z.max(); w = np.exp(Z - m); L = -m - math.log(w.sum()); w /= w.sum(); p = np.zeros(M); tot = 0.
        for s in range(S):
            if full and w[s].sum() < 1e-5: continue
            key[:] = 0
            for j in range(subs.shape[1]):
                if subs[s, j] < 0: break
                for e in range(E): key[e] |= X[subs[s, j], e] << j
            for e in range(E): d[key[e]] += y[e]
            if full:
                tot += w[s].sum(); val[:] = -1
                for i in range(M):
                    k = 0
                    for j in range(subs.shape[1]):
                        if subs[s, j] >= 0: k |= Xn[subs[s, j], i] << j
                    x = d[k] + E
                    if val[x] < 0:
                        z = 0.
                        for r in range(R): z += w[s, r] * tab[x, r]
                        val[x] = z
                    p[i] += val[x]
                for e in range(E): d[key[e]] = 0
            else:
                for r in range(R): Z[s, r] = lp[s] + lr[r]
                for e in range(E):
                    x = abs(d[key[e]]); d[key[e]] = 0
                    if x:
                        for r in range(R): Z[s, r] += H[x, r]
    return L, p / tot


def raw(X, Y, Xn, most=8, memo={}):
    """no g: a table over any set of up to `most` of the raw bits"""
    N = len(X); most = min(most, N)
    if (N, most) not in memo:
        subs = [s + (-1,) * (most - len(s)) for m in range(most + 1) for s in itertools.combinations(range(N), m)]
        memo[N, most] = np.array(subs), np.array([-math.log(most + 1) - math.log(math.comb(N, sum(i >= 0 for i in s))) for s in subs])
    subs, lp = memo[N, most]; H, lr = tables(len(Y)); return raw_core(X.astype(np.int64), 2 * Y.astype(np.int64) - 1, Xn.astype(np.int64), subs, lp, H, lr, RATES)


# ---- hidden truth

def hidden_g(rng, n, k):
    K = 1 << k
    while True:
        g = rng.permutation(np.arange(1 << n) % K)  # every symbol equally often
        if all((g != g[np.arange(1 << n) ^ 1 << i]).any() for i in range(n)): return g


def reader(rng, K, m):
    """a random table over (symbol, m bits) that needs the symbol and every bit"""
    while True:
        F = rng.integers(0, 2, (1 << m, K))
        if (F != F[:, :1]).any() and all((F != F[np.arange(1 << m) ^ 1 << i]).any() for i in range(m)): return F


class World:
    def __init__(self, seed, n, k, N=12, noise=.1, kinds=0, nothing=False):
        """kinds: number of different readers there are (0: every task its own). nothing: every task has its own g and wires"""
        self.rng = np.random.default_rng([seed, n, k, 77]); self.n, self.K, self.N, self.noise, self.nothing = n, 1 << k, N, noise, nothing
        self.S = tuple(sorted(self.rng.choice(N, n, False).tolist())); self.g = hidden_g(self.rng, n, k); self.k = k
        self.pool = [self.make() for _ in range(kinds)]

    def make(self):
        m = int(self.rng.integers(0, MOST + 1)); S, g = self.S, self.g
        if self.nothing: S = tuple(sorted(self.rng.choice(self.N, self.n, False).tolist())); g = hidden_g(self.rng, self.n, self.k)
        return S, g, tuple(self.rng.choice([i for i in range(self.N) if i not in S], m, False).tolist()), reader(self.rng, self.K, m)

    def task(self): return self.pool[self.rng.integers(len(self.pool))] if self.pool else self.make()

    def clean(self, f, X): return f[3][column(X, f[2]), f[1][column(X, f[0])]]

    def data(self, f, E):
        X = self.rng.integers(0, 2, (self.N, E)); return X, self.clean(f, X) ^ (self.rng.random(E) < self.noise)

    def visible(self, fs):
        """g as far as the readers fs can tell its symbols apart"""
        code = np.concatenate([f[3] for f in fs]).T; return np.unique(code, axis=0, return_inverse=True)[1].ravel()[self.g]


def same_partition(a, b): return len(set(zip(a, b))) == len(set(a)) == len(set(b))


def on_wires(S, g, S0):
    """g over S, written as a table over the wires S0 plus those of S not in it (to compare functions with different wires)"""
    U = sorted(set(S) | set(S0)); X = (np.arange(1 << len(U))[None] >> np.arange(len(U))[:, None]) & 1; at = {i: j for j, i in enumerate(U)}
    return np.asarray(g)[column(X, [at[i] for i in S])], X, at


def compare(S, g, S0, g0):
    """(same partition, share of entries right under the best relabelling)"""
    from scipy.optimize import linear_sum_assignment as lsa
    a, X, at = on_wires(S, g, S0); b = np.asarray(g0)[column(X, [at[i] for i in S0])]
    M = np.zeros((max(a.max(), b.max()) + 1,) * 2); np.add.at(M, (a, b), 1); i, j = lsa(-M); return bool(same_partition(a, b)), M[i, j].sum() / len(a)


def check():
    rng = np.random.default_rng(1); worst = [0, 0, 0]
    for trial in range(30):  # the loss against a sum over every table of the reader, one by one
        N, E, K, S = 4, 9, 2, (0, 2); X = rng.integers(0, 2, (1, N, E)); Y = rng.integers(0, 2, (1, E)); g = rng.integers(0, K, 4); T = Tasks(X, Y); sub, lp = others(N, S); P = 0.
        for s, l in zip(sub, lp):
            bits = [i for i in s if i >= 0]; C = K << len(bits); cell = g[column(X[0], S)] + K * column(X[0], bits)
            for F in range(1 << C):
                bad = int((((F >> cell) & 1) != Y[0]).sum()); P += math.exp(l) / 2 ** C * np.mean(RATES ** bad * (1 - RATES) ** (E - bad))
        worst[0] = max(worst[0], abs(-math.log(P) - T.loss(S, g, K)[0]))
    for trial in range(20):  # the change of every entry against the whole loss computed again; and a descent never lies about its state
        N, E, K, S = 7, 60, 4, (1, 2, 5, 6); X = rng.integers(0, 2, (3, N, E)); Y = rng.integers(0, 2, (3, E)); g = rng.integers(0, K, 16); T = Tasks(X, Y); D, _, lp = T.view(S)
        for v in range(16):
            d = gather(D, g, K); Z = sums(d, T.H); Z1 = Z.copy(); L = np.zeros((3, K)); entry(D, d, Z, g, v, K, T.H, lp, T.lr, L, d, Z1)
            for b in range(K):
                h = g.copy(); h[v] = b; worst[1] = max(worst[1], np.abs(T.loss(S, h, K) - L[:, b]).max())
                d2, Z2, h2 = d.copy(), Z.copy(), g.copy(); put(D, d2, Z2, Z1, h2, v, b, T.H); worst[1] = max(worst[1], np.abs(Z2 - sums(gather(D, h, K), T.H)).max())
        Xn = rng.integers(0, 2, (N, 50)); L, _ = through_g(X[0], Y[0], S, g, K, Xn); worst[2] = max(worst[2], abs(L - T.loss(S, g, K)[0]))
    for trial in range(3):
        N, E = 5, 40; X, Y, Xn = rng.integers(0, 2, (N, E)), rng.integers(0, 2, E), rng.integers(0, 2, (N, 30)); subs = [q for m in range(6) for q in itertools.combinations(range(N), m)]
        L, p = predict(X, Y, np.array([column(X, q) for q in subs]), np.array([-math.log(6) - math.log(math.comb(5, len(q))) for q in subs]), np.array([column(Xn, q) for q in subs]))
        L2, p2 = raw(X, Y, Xn); worst[2] = max(worst[2], abs(L - L2), np.abs(p - p2).max())
    print('largest difference: loss', worst[0], 'change', worst[1], 'predictor', worst[2]); assert max(worst) < 1e-8


NEW = (8, 16, 32, 64, 128, 256, 512)


def errors(w, fs, seed, methods, sizes=NEW, M=2000):
    """methods: name -> function (X, Y, Xn) -> (nats, chance of 1). Mean error against the noiseless answer, per method and number of examples; the same data for all"""
    r = {m: np.zeros((len(fs), len(sizes))) for m in methods}; rng = np.random.default_rng([seed, 991])
    for i, f in enumerate(fs):
        X, Y = w.data(f, max(sizes)); Xn = rng.integers(0, 2, (w.N, M)); y = w.clean(f, Xn)
        for j, e in enumerate(sizes):
            for m, h in methods.items(): r[m][i, j] = ((h(X[:, :e], Y[:e], Xn)[1] > .5) != (y == 1)).mean()
    return r


def experiment(n, k, seed, T, E, kinds=0, nothing=False, own=6, new=20, told=True, noise=.1):
    """one world. Returns everything measured, as a dictionary"""
    w = World(seed, n, k, kinds=kinds, nothing=nothing, noise=noise); fs = [w.task() for _ in range(T)]; d = [w.data(f, E) for f in fs]; t0 = time.time(); R = dict(n=n, k=k, seed=seed, T=T, E=E, kinds=kinds, nothing=nothing)
    ts = Tasks(np.array([a for a, _ in d]), np.array([b for _, b in d])); total, S, g, K = ts.learn(seed=seed); R['seconds'] = round(time.time() - t0, 1); rng = np.random.default_rng([seed, 5])
    R['found'] = dict(wires=S, K=K, g=g.tolist(), total=total); R['true'] = dict(wires=w.S, K=w.K, g=w.g.tolist())
    Xn = [rng.integers(0, 2, (w.N, 2000)) for _ in fs]; yn = [w.clean(f, x) for f, x in zip(fs, Xn)]; err = lambda p, y: float(((p > .5) != (y == 1)).mean())
    a = [through_g(x, y, S, g, K, q) for (x, y), q in zip(d, Xn)]; b = [raw(x, y, q) for (x, y), q in zip(d, Xn)]
    La, Lb = np.array([x for x, _ in a]), np.array([x for x, _ in b]); R['used'] = dict(shared=np.mean([err(p, y) for (_, p), y in zip(a, yn)]), none=np.mean([err(p, y) for (_, p), y in zip(b, yn)]))
    R['nats'] = dict(shared=float(total), none=float(Lb.sum()), gated=float(lngth(len(S), K, w.N) + (np.logaddexp(-La, -Lb) * -1 + math.log(2)).sum()), tasks_using_g=int((La < Lb).sum()))
    o = []
    for i in range(min(own, T)):
        t1, S1, g1, K1 = Tasks(d[i][0][None], d[i][1][None]).learn(seed=seed); o.append((t1, S1, g1, K1, err(through_g(*d[i], S1, g1, K1, Xn[i])[1], yn[i]), err(a[i][1], yn[i]), err(b[i][1], yn[i]), Lb[i]))
    R['own'] = dict(tasks=len(o), error=np.mean([x[4] for x in o]), shared_same_tasks=np.mean([x[5] for x in o]), none_same_tasks=np.mean([x[6] for x in o]), nats=float(sum(x[0] for x in o)), none_nats=float(sum(x[7] for x in o)))
    if nothing: return R
    vis = w.visible(fs); R['right'], R['entries'] = compare(S, g, w.S, w.g); R['right_visible'] = compare(S, g, w.S, vis)[0]; R['g_visible'] = same_partition(vis, w.g)
    R['true_total'] = float(ts.loss(w.S, w.g, w.K).sum() + lngth(n, w.K, w.N))
    if told:  # the three rules, with wires and K told, the same six random starts
        R['rules'] = {}
        for rule in ('sum', 'votes', 'half'):
            x, h = ts.table(w.S, w.K, rule, 6, seed); q = compare(w.S, h, w.S, w.g); R['rules'][rule] = (q[0], q[1], x + lngth(n, w.K, w.N) - R['true_total'])
    X, Y = w.data(fs[0], T * E); _, S2, g2, K2 = Tasks(X[None], Y[None]).learn(seed=seed); _, S1, g1, K1 = o[0][:4]; R['one_task_right'] = compare(S1, g1, w.S, w.g); R['one_task_same_total_right'] = compare(S2, g2, w.S, w.g)
    v1 = w.visible(fs[:1]); R['one_task_best'] = compare(w.S, v1, w.S, w.g); R['one_task_same_total_reaches_best'] = compare(S2, g2, w.S, v1)[0]  # what this one reader can show of g with endless examples
    h = rng.permutation(np.arange(1 << n) % w.K); Sr = tuple(sorted(rng.choice(w.N, n, False).tolist())); way = lambda S, g, K: lambda X, Y, Q: through_g(X, Y, S, g, K, Q)
    keep = w.pool; w.pool = []; w.rng = np.random.default_rng([seed, 4242]); fresh = [w.task() for _ in range(new)]; w.pool = keep  # new tasks always have readers of their own
    r = errors(w, fresh, seed, dict(learned=way(S, g, K), one_task=way(S1, g1, K1), one_task_same_total=way(S2, g2, K2), random_true_wires=way(w.S, h, w.K), random=way(Sr, h, w.K), wires_only=way(w.S, np.arange(1 << n), 1 << n), one_task_best=way(w.S, v1, w.K), true=way(w.S, w.g, w.K), none=raw))
    R['new'] = {m: x.mean(0).round(4).tolist() for m, x in r.items()}; R['new_tasks_below_5'] = {m: (x <= .05).mean(0).round(3).tolist() for m, x in r.items()}; R['all_seconds'] = round(time.time() - t0, 1)
    return R


if __name__ == '__main__' and sys.argv[1:] == ['check']: check()
elif __name__ == '__main__':
    import json
    a = dict(x.split('=') for x in sys.argv[2:]); print(json.dumps(experiment(**{k: int(v) for k, v in a.items()}), default=lambda x: x.item() if hasattr(x, 'item') else list(x)), flush=True)
