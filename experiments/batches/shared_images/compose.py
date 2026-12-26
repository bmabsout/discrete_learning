"""
PART B, the learner. F_t is a COUNT: yes if sum_o w_o * (number of places where output o is on) > b, whole w_o in -6..6, whole b.
Loss log(1 + exp(-beta y (sum - b - 1/2))) in nats, beta the best of BETAS for each task. A new shared table g is learned as in library.py: F_t on 60 images, g on the task's others,
one entry at a time, exact change for every entry and task, pick by tasks helped minus hurt, result = majority over the last half of rounds.
A layer = (source, table); 'wide': the 21 pixels a composed function can see (5x5 without corners), as one table over the windows seen in learning.
"""
from figures import images, tasks, truth, KINDS
from library import *


@njit(cache=True)
def soft(x):
    """log(1 + exp(x)) without overflow"""
    return x + np.log1p(np.exp(-x)) if x > 0 else np.log1p(np.exp(x))


@njit(cache=True)
def nats(s, y, b, beta):
    l = 0.
    for i in range(len(y)): l += soft(-beta * y[i] * (s[i] - b - .5))
    return l


@njit(cache=True)
def best_b(s, y, beta):
    """convex in b: Newton with short steps, then the better of the two whole numbers"""
    b = np.mean(s) - .5
    for _ in range(15):
        g = h = 0.
        for i in range(len(y)):
            p = 1 / (1 + np.exp(min(max(beta * y[i] * (s[i] - b - .5), -40.), 40.))); g += beta * y[i] * p; h += beta * beta * p * (1 - p)
        d = min(max(g / max(h, 1e-9), -4.), 4.); b -= d
        if abs(d) < .05: break
    lo = np.floor(b); l0, l1 = nats(s, y, lo, beta), nats(s, y, lo + 1, beta)
    return (l0, lo) if l0 <= l1 else (l1, lo + 1)


@njit(cache=True)
def fit_counts(M, y, beta, W=3, steps=30):
    """M (images, outputs) counts -> w, b: always the single change (one weight to any value, best b) that lowers the loss most"""
    N, k = M.shape; w = np.zeros(k); m = np.zeros(N); l, b = best_b(m, y, beta)
    for _ in range(steps):
        best, bj, bn, bb = l - 1e-9, -1, 0, b
        for j in range(k):
            for new in range(-W, W + 1):
                if new != w[j]:
                    l2, b2 = best_b(m + (new - w[j]) * M[:, j], y, beta)
                    if l2 < best: best, bj, bn, bb = l2, j, new, b2
        if bj < 0: break
        m += (bn - w[bj]) * M[:, bj]; w[bj] = bn; b = bb; l = best
    return w, b


@njit(cache=True)
def effects(g, C, y, w, off, table, middle, out):
    """exact change of one task's loss for every entry of g (k, size). off (images): whole number, everything else on the yes side; table[middle + m] =
    loss at margin m + 1/2. With s = sum - b - 1: margin = y (sum - b - 1/2) = s + 1/2 for yes and (-s - 1) + 1/2 for no"""
    k, S = g.shape; P = C.shape[1]; n = np.zeros(S, np.int64); codes = np.empty(P, np.int64); out[:] = 0
    for i in range(len(y)):
        a, s = 0, off[i]
        for p in range(P):
            e = C[i, p]
            if n[e] == 0: codes[a] = e; a += 1
            n[e] += 1
            for o in range(k): s += w[o] * g[o, e]
        z = y[i]; at = middle + (s if z > 0 else -s - 1); base = table[at]
        for q in range(a):
            e = codes[q]
            for o in range(k):
                if w[o]: out[o, e] += table[at + z * w[o] * n[e] * (1 - 2 * g[o, e])] - base
        for q in range(a): n[codes[q]] = 0


MIDDLE = 12000
def losses(beta):
    """loss at margin m + 1/2, for whole m from -MIDDLE"""
    return np.logaddexp(0, -beta * (np.arange(-MIDDLE, MIDDLE + 1) + .5))


BETAS = (.03, .06, .12, .25, .5, 1., 2.)


@njit(cache=True)
def fit_scaled(M, y, W=6):
    best = 1e18
    for beta in BETAS:
        w, b = fit_counts(M, y, beta, W); l = nats(M @ w, y, b, beta)
        if l < best - 1e-9: best = l; out = (w, b, beta)
    return out


CROSS21 = [(r, c) for r in range(5) for c in range(5) if (r, c) not in ((0, 0), (0, 4), (4, 0), (4, 4))]


def wide(X):
    """codes of 3x3 windows (N, 144) -> codes of the 21 pixels at 10x10 places"""
    q = X.reshape(-1, 12, 12).astype(np.int64); m = np.zeros((len(X), 14, 14), np.int64)
    for j in range(9): r, c = divmod(j, 3); m[:, r:r + 12, c:c + 12] = (q >> j) & 1
    return sum(m[:, r:r + 10, c:c + 10] << i for i, (r, c) in enumerate(CROSS21)).reshape(len(X), -1)


def on(layers, X):
    """(N, all outputs): number of places where each output is on"""
    if layers and layers[0][0] == 'wide':
        (_, (seen, g)), = layers; c = wide(X); i = np.minimum(np.searchsorted(seen, c), len(seen) - 1); return ((g[:, i] * (seen[i] == c)).sum(2)).T.astype(float)
    return np.concatenate([t[:, c].sum(2).T for (_, t), c in zip(layers, codes_of(layers, X))], 1).astype(float) if layers else np.zeros((len(X), 0))


def learn(sets, layers, source, k, rng, rounds=40, few=60, most=64, rule='votes', start=.5, guide=None):
    """-> the new layer. guide (one table, 512): the votes are fitted to ITS counts instead of the first output's (the other outputs get weight 0)"""
    if source == 'wide':
        raw = [wide(X) for X, _ in sets]; seen = np.unique(np.concatenate([c.ravel() for c in raw])); C = [np.searchsorted(seen, c) for c in raw]; size = len(seen)
    else:
        size = 512; C = [codes_of(layers + [(source, np.zeros((k, 512), int))], X)[-1].astype(np.int64) for X, _ in sets]
    g = (rng.random((k, size)) < start).astype(np.int64) if np.isscalar(start) else start.copy(); held = np.zeros(g.shape); old = [on(layers, X) for X, _ in sets]; E = np.empty((len(sets), k, size)); q = old[0].shape[1]
    for t in range(rounds):
        J = []
        for (X, y), O, c in zip(sets, old, C):
            p = rng.permutation(len(y)); a, b = p[:few], p[few:]
            M = g[:, c[a]].sum(2).T.astype(float)
            if guide is not None: M[:] = 0; M[:, 0] = guide[c[a]].sum(1)
            w, b0, beta = fit_scaled(np.concatenate([O[a], M], 1), y[a].astype(float)); J.append((c[b], y[b].astype(np.int64), w[q:].astype(np.int64), (O[b] @ w[:q] - b0 - 1).astype(np.int64), losses(beta)))
        for n in range(most):
            for j, (c, y, w, off, table) in enumerate(J): effects(g, c, y, w, off, table, MIDDLE, E[j])
            s = E.sum(0)
            if rule == 'votes': h = (E < -1e-9).sum(0) - (E > 1e-9).sum(0) - s / (1 + np.abs(s)); i = int(np.argmax(h)); good = h.flat[i] >= 1
            else: i = int(np.argmin(s)); good = s.flat[i] < -1e-9
            if not good: break
            g.flat[i] ^= 1
        if t >= rounds // 2: held += 2 * g - 1
    g = np.where(held == 0, g, held > 0).astype(np.int64)
    return ('wide', (seen, g)) if source == 'wide' else (source, g)


def errors(layers, trains, tests):
    out = []
    for (X, y), (X2, y2) in zip(trains, tests):
        w, b, _ = fit_scaled(on(layers, X), y.astype(float)); out.append(np.mean((on(layers, X2) @ w > b) != (y2 > 0)))
    return np.array(out)


def true_layers():
    T = taps('cross'); bits = (np.arange(512)[:, None] >> np.arange(9)) & 1; at = {t: bits[:, i] for i, t in enumerate(T)}
    return [(-1, truth()), ((0, 'cross'), ((at[0, 1, 0] | at[0, 1, 2]) & (at[1, 0, 1] | at[1, 2, 1])).astype(np.int64)[None])]


def check():
    rng = np.random.default_rng(1); y = rng.choice([-1, 1], 25); C = rng.integers(0, 40, (25, 100)); worst = 0
    for k in (1, 2, 4):
        g = rng.integers(0, 2, (k, 40)); w = rng.integers(-6, 7, k); off = rng.integers(-5, 5, 25); E = np.empty((k, 40)); effects(g, C, y, w, off, losses(.7), MIDDLE, E)
        L = lambda g: np.logaddexp(0, -.7 * y * (off + .5 + w @ g[:, C].sum(2))).sum()
        for o in range(k):
            for e in range(40): h = g.copy(); h[o, e] ^= 1; worst = max(worst, abs(L(h) - L(g) - E[o, e]))
    print('exact effects against brute force, largest difference', worst); assert worst < 1e-9


if __name__ == '__main__':
    check()
