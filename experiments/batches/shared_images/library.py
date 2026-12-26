"""
A small library of shared functions, learned one after another. shared_g.py stays as it was.
A layer = (source, table): source -1: the 3x3 window of pixels; source (l, o): the 3x3 window of output o of layer l, which makes the
function one of a 5x5 window of pixels, at 10x10 places. Earlier layers are fixed while a new one is learned; the votes may read all of them.
"""
from shared_g import *
from numba import njit


def window(b):
    """(N, side, side) of 0/1 -> codes of its 3x3 windows, (N, (side - 2)^2)"""
    m = b.shape[1] - 2
    return sum(b[:, r:r + m, c:c + m].astype(np.int16) << (3 * r + c) for r in range(3) for c in range(3)).reshape(len(b), -1).astype(np.int16)


def taps(name):
    """Nine places of an earlier layer's map that a composed function reads: (output, row, column). 'oN' output N in a 3x3 square, 'oNd2' with
    gaps of one, 'cross': outputs 0 and 1 at the middle and its four neighbours (without output 1 at the middle)"""
    if name == 'cross':
        c = [(1, 1), (0, 1), (1, 0), (1, 2), (2, 1)]
        return [(0, *p) for p in c] + [(1, *p) for p in c[1:]]
    d = 2 if name.endswith('d2') else 1
    return [(int(name[1]), d * r, d * c) for r in range(3) for c in range(3)]


def tapped(maps, T):
    """maps (outputs, N, side, side) of 0/1 -> codes (N, places)"""
    m = maps.shape[2] - max(max(r, c) for _, r, c in T)
    return sum(maps[o][:, r:r + m, c:c + m].astype(np.int16) << i for i, (o, r, c) in enumerate(T)).reshape(maps.shape[1], -1).astype(np.int16)


def codes_of(layers, X):
    """The codes each layer reads, layer by layer"""
    out = []
    for source, table in layers:
        if source == -1:
            out.append(X)
        else:
            l, o = source
            c = X if l == -2 else out[l]; side = int(round(c.shape[1] ** .5))
            if isinstance(o, str):          # l = -2: the middle pixels themselves
                maps = ((X >> 4) & 1)[None] if l == -2 else layers[l][1][:, c]
                out.append(tapped(maps.reshape(len(maps), -1, side, side), taps(o)))
            else:
                out.append(window(layers[l][1][o][c].reshape(-1, side, side)))
    return out


def outputs(g, C):
    """(N, k * places) of -1/+1"""
    return (2 * g[:, C] - 1).transpose(1, 0, 2).reshape(len(C), -1).astype(np.float32)


def read(layers, X):
    return np.concatenate([outputs(t, c) for (_, t), c in zip(layers, codes_of(layers, X))] + [np.ones((len(X), 1), np.float32)], 1)


@njit(cache=True)
def effects_new(g, C, y, w, offset, table, middle, out):
    """Exact change of one task's loss for every entry of the new table g; offset: the votes of everything else, per image"""
    k, P = w.shape
    D, seen, codes = np.zeros((k, 512), np.int64), np.zeros(512, np.bool_), np.empty(P, np.int64)
    out[:] = 0
    for i in range(C.shape[0]):
        n, s = 0, offset[i]
        for p in range(P):
            e = C[i, p]
            if not seen[e]:
                seen[e] = True; codes[n] = e; n += 1
        for o in range(k):
            for p in range(P):
                D[o, C[i, p]] += w[o, p]
            for a in range(n):
                s += D[o, codes[a]] if g[o, codes[a]] else -D[o, codes[a]]
        base = table[middle + y[i] * s]
        for o in range(k):
            for a in range(n):
                d = D[o, codes[a]]
                if d:
                    out[o, codes[a]] += table[middle + y[i] * (s - 2 * d if g[o, codes[a]] else s + 2 * d)] - base
                    D[o, codes[a]] = 0
        for a in range(n):
            seen[codes[a]] = False


def new_layer(sets, layers, source, k, rng, K=8, Kold=8, beta=.25, rounds=60, few=60, most=64, rule='votes', judge=None):
    """sets [(X, y)], layers fixed. The new table is learned as in shared_g.learn. Each F_t: Kold votes on the fixed layers, learned
    first, then K votes on the new table alone. -> table (k, 512)"""
    g = rng.integers(0, 2, (k, 512)); held = np.zeros(g.shape)
    old = [read(layers, X) if layers else np.ones((len(X), 1), np.float32) for X, _ in sets]
    new = [codes_of(layers + [(source, g)], X)[-1] for X, _ in sets]
    P = new[0].shape[1]; middle = 4 * (K + Kold); table = loss(np.arange(-middle, middle + 1), beta); E = np.empty((len(sets), k, 512))
    for t in range(rounds):
        J = []
        for (X, y), A, C in zip(sets, old, new):
            p = rng.permutation(len(y)); a, b = p[:few], p[few:]
            off = np.zeros(len(y), np.int64)
            if layers and Kold:
                v = fit(A[a], y[a], Kold, beta, sweeps=3); off = (A[:, v[:, 0]] * v[:, 1]).sum(1).astype(np.int64)
            B = outputs(g, C[a]); w = np.zeros(k * P, np.int64); v = fit_from(B, y[a], off[a], K, beta)
            np.add.at(w, v[:, 0], v[:, 1]); J.append((C[b], y[b], w.reshape(k, P), off[b]))
        for n in range(most):
            for j, (C, y, w, off) in enumerate(J):
                effects_new(g, C, y, w, off, table, middle, E[j])
            s = E.sum(0)
            if rule == 'votes' and len(sets) > 1:
                h = (E < -1e-9).sum(0) - (E > 1e-9).sum(0) - s / (1 + np.abs(s)); pick = int(np.argmax(h)); good = h.flat[pick] >= 1
            else:
                pick = int(np.argmin(s)); good = s.flat[pick] < -1e-9
            if not good:
                break
            g.flat[pick] ^= 1
        if t >= rounds // 2:
            held += 2 * g - 1
    return np.where(held == 0, g, held > 0).astype(np.int64)


def fit_from(B, y, off, K, beta, sweeps=3):
    """`fit` with votes already given: off per image"""
    yB = B * y[:, None].astype(np.float32); m = (y * off).astype(np.float64); v = np.zeros((K, 2), np.int64)
    for sweep in range(sweeps + 1):
        changed = 0
        for q in range(K):
            if sweep:
                m = m - yB[:, v[q, 0]] * v[q, 1]
            d = ((loss(m + 1, beta) - loss(m - 1, beta)) @ yB) / 2
            j = int(np.argmax(np.abs(d))); s = -1 if d[j] > 0 else 1
            if sweep and v[q, 1] * d[v[q, 0]] <= s * d[j] + 1e-7:
                j, s = v[q]
            changed += (j, s) != (v[q, 0], v[q, 1]); v[q] = j, s; m = m + yB[:, j] * s
        if not changed:
            break
    return v


def layers_error(layers, trains, tests, beta=.1):
    out = []
    for (X, y), (X2, y2) in zip(trains, tests):
        out.append(error(read(layers, X2), y2, fit_dense(read(layers, X), y, 1, beta)))
    return out


def check_library():
    rng = np.random.default_rng(1); X = rng.choice(rng.integers(0, 512, 60), (25, 144)).astype(np.int16); y = rng.choice([-1, 1], 25)
    g1 = rng.integers(0, 2, (2, 512))
    for source in (-1, (0, 1), (0, 'cross'), (0, 'o1d2'), (-2, 'o0d2')):
        g = rng.integers(0, 2, (2, 512)); layers = [(-1, g1), (source, g)]
        C = codes_of(layers, X)[1]; P = C.shape[1]
        w = rng.integers(-1, 2, (2, P)); off = rng.integers(-3, 4, 25); E = np.empty((2, 512)); effects_new(g, C, y, w, off, loss(np.arange(-999, 1000), .3), 999, E)
        total = lambda g: loss(y * (off + outputs(g, codes_of([(-1, g1), (source, g)], X)[1]) @ w.ravel()), .3).sum()
        worst = 0
        for o in range(2):
            for e in range(512):
                q = g.copy(); q[o, e] ^= 1; worst = max(worst, abs(total(q) - total(g) - E[o, e]))
        print('source', source, 'places', P, 'largest difference', worst); assert worst < 1e-9


if __name__ == '__main__':
    check_library()
