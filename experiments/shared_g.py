"""
One Boolean table g (9 bits in: a 3x3 window; k bits out), shared by many yes/no image tasks, each with its own votes F_t.

Images: 14x14 pixels (28x28 averaged 2x2; CIFAR grey, middle 28x28), one bit each: brighter than the image's own mean.
F_t: at most K votes of +1 or -1. A vote is [number of places in a region where output o of g is on >= threshold], or its
opposite, or a constant. 'place': a region is one of the 144 places. 'pool': g everywhere; 25 regions of 4x4 places (step 2),
thresholds 1, 3, 6, 10. Answer yes if the sum of votes is > 0 (0 counts as half an error).
Loss: log(1 + exp(-beta y s)), in nats, summed over images.
F_t is learned by exchanging one vote at a time for the exactly best one. g is learned by changing one entry at a time;
the exact change of the loss of every task is computed for each of the 512 k entries at once (`effects`).
"""
import gzip
import os
import tarfile

import numpy as np
from numba import njit

LEARN, HELD = (0, 1, 2, 3, 4, 5), (6, 7, 8, 9)     # classes of digits and clothes


# ---------------------------------------------------------------- data
def read(root, name, part):
    if name == 'cifar':
        t = tarfile.open(os.path.join(root, name, 'cifar-10-binary.tar.gz'))
        files = [f'cifar-10-batches-bin/data_batch_{i}.bin' for i in range(1, 6)] if part == 'train' else ['cifar-10-batches-bin/test_batch.bin']
        d = np.concatenate([np.frombuffer(t.extractfile(f).read(), np.uint8).reshape(-1, 3073) for f in files])
        x = np.tensordot(d[:, 1:].reshape(-1, 3, 32, 32).astype(np.float32), np.float32([.299, .587, .114]), (1, 0))
        return x[:, 2:30, 2:30], d[:, 0].astype(np.int64)
    x, y = (gzip.open(os.path.join(root, name, f'{part}-{k}-ubyte.gz')).read() for k in ('images-idx3', 'labels-idx1'))
    x, y = np.frombuffer(x, np.uint8, offset=16).reshape(-1, 28, 28), np.frombuffer(y, np.uint8, offset=8).astype(np.int64)
    if name == 'letters':
        x, y = x.transpose(0, 2, 1), y - 1
    return x, y


def codes(x):
    """(N, 28, 28) -> (N, 144): the window's 9 bits as a number, bit j = pixel (j // 3, j % 3)"""
    s = x.astype(np.float32).reshape(-1, 14, 2, 14, 2).mean((2, 4))
    b = (s > s.mean((1, 2), keepdims=True)).astype(np.int64)
    out = sum(b[:, r:r + 12, c:c + 12] << (3 * r + c) for r in range(3) for c in range(3))
    return out.reshape(-1, 144).astype(np.int16)


class Data:
    """codes of every image by data set and part, and where each class is; made once and kept in root/NAME.npz"""
    def __init__(self, root, names):
        self.x, self.where = {}, {}
        for name in names:
            f = os.path.join(root, name + '.npz')
            if not os.path.exists(f):
                out = {}
                for part in ('train', 't10k'):
                    x, y = read(root, name, part)
                    out[part + '_x'], out[part + '_y'] = codes(x), y
                np.savez(f, **out)
            z = np.load(f)
            for part in ('train', 't10k'):
                self.x[f'{name}_{part}'], y = z[part + '_x'], z[part + '_y']
                self.where[f'{name}_{part}'] = [np.flatnonzero(y == c) for c in range(y.max() + 1)]


def draw(data, task, n, part, rng, shuffled=False):
    """task = (data set, classes yes, classes no). n images per side -> codes, y in {-1, 1}"""
    name, yes, no = task
    key, xs, ys = f'{name}_{part}', [], []
    for side, group in ((1, yes), (-1, no)):
        for j, c in enumerate(group):
            m = n // len(group) + (j < n % len(group))
            i = data.where[key][c]
            xs.append(data.x[key][rng.choice(i, min(m, len(i)), replace=False)]); ys += [side] * len(xs[-1])
    x, y = np.concatenate(xs), np.array(ys, np.int64)
    if shuffled:
        y = rng.permutation(y)
    return x, y


def tasks_from(names, classes, count, rng):
    """`count` different tasks: one class against one, or two against two; data sets take turns"""
    assert count <= 1000
    out, seen = [], set()
    while len(out) < count:
        name = names[len(out) % len(names)]
        m = 1 + rng.integers(2)
        if len(classes[name]) < 2 * m:
            m = 1
        c = rng.permutation(classes[name])[:2 * m]
        a, b = sorted((tuple(sorted(int(v) for v in c[:m])), tuple(sorted(int(v) for v in c[m:]))))
        if (name, a, b) not in seen:
            seen.add((name, a, b)); out.append((name, a, b))
    return out


# ---------------------------------------------------------------- F_t
def form(name):
    """-> places of each region (regions, places), thresholds"""
    if name == 'place':
        return np.arange(144).reshape(-1, 1), np.array([1])
    at = np.arange(144).reshape(12, 12)
    return np.array([at[r:r + 4, c:c + 4].ravel() for r in range(0, 9, 2) for c in range(0, 9, 2)]), np.array([1, 3, 6, 10])


@njit(cache=True)
def features(g, X, R, H):
    """g (k, 512) of 0/1, X codes -> (images, k * regions * thresholds + 1) of -1/+1; the last is constant"""
    k, N, nR, nH = g.shape[0], X.shape[0], R.shape[0], len(H)
    out = np.ones((N, k * nR * nH + 1), np.float32)
    on = np.empty(X.shape[1], np.int64)
    for i in range(N):
        for o in range(k):
            for p in range(X.shape[1]):
                on[p] = g[o, X[i, p]]
            for r in range(nR):
                c = 0
                for j in range(R.shape[1]):
                    c += on[R[r, j]]
                for h in range(nH):
                    if c < H[h]:
                        out[i, (o * nR + r) * nH + h] = -1
    return out


def loss(m, beta):
    return np.logaddexp(0, -beta * m)


def fit(B, y, K, beta, votes=None, sweeps=6, rng=None):
    """Votes (K, 2): feature and sign. Each vote in turn is exchanged for the exactly best one given the others.
    Starting from nothing the votes are first added one by one."""
    yB = B * y[:, None].astype(np.float32)
    start = votes is None
    v = np.zeros((K, 2), np.int64) if start else votes.copy()
    m = np.zeros(len(y)) if start else (yB[:, v[:, 0]] * v[:, 1]).sum(1).astype(np.float64)
    for sweep in range(sweeps + start):
        changed = 0
        for q in range(K):
            if not (start and sweep == 0):
                m = m - yB[:, v[q, 0]] * v[q, 1]
            up, down = loss(m + 1, beta), loss(m - 1, beta)
            d = ((up - down) @ yB) / 2              # loss of a vote = mean of up and down, + or - this
            j = int(np.argmax(np.abs(d))); s = -1 if d[j] > 0 else 1
            if not (start and sweep == 0) and v[q, 1] * d[v[q, 0]] <= s * d[j] + 1e-7:
                j, s = v[q]                         # no better than what was there
            changed += (j, s) != (v[q, 0], v[q, 1])
            v[q] = j, s
            m = m + yB[:, j] * s
        if not changed:
            break
    return v


@njit(cache=True)
def dense_steps(yB, y, w, W, beta, sweeps, order):
    m = np.zeros(len(y))
    for j in range(len(w)):
        for i in range(len(y)):
            m[i] += w[j] * yB[i, j]
    for sweep in range(sweeps):
        changed = 0
        for j in order:
            best, to = 0., w[j]
            for new in (w[j] - 1, w[j] + 1):
                if abs(new) <= W:
                    d = 0.
                    for i in range(len(y)):
                        d += np.log1p(np.exp(-beta * (m[i] + (new - w[j]) * yB[i, j]))) - np.log1p(np.exp(-beta * m[i]))
                    if d < best - 1e-9:
                        best, to = d, new
            if to != w[j]:
                for i in range(len(y)):
                    m[i] += (to - w[j]) * yB[i, j]
                w[j] = to; changed += 1
        if not changed:
            break


def fit_dense(B, y, W, beta, sweeps=20):
    """The other reader: every feature has a whole number of votes from -W to W; from 0, one number at a time changes by 1 when that
    lowers the loss exactly. The order starts with the features that separate the two sides most. -> votes as in `fit`"""
    yB = B * y[:, None].astype(np.float32)
    w = np.zeros(B.shape[1], np.int64)
    dense_steps(yB, y, w, W, beta, sweeps, np.argsort(-np.abs(yB.sum(0)), kind='stable'))
    j = np.repeat(np.arange(len(w)), np.abs(w))
    return np.stack([j, np.sign(w[j])], 1) if len(j) else np.array([[B.shape[1] - 1, 1]])


def error(B, y, v):
    m = y * (B[:, v[:, 0]] * v[:, 1]).sum(1)
    return float(np.mean((m < 0) + .5 * (m == 0)))


# ---------------------------------------------------------------- g
@njit(cache=True)
def effects(g, X, y, V, R, H, beta):
    """The exact change of the summed loss of ONE task when an entry of g is flipped: (k, 512)"""
    k, N, nR, nH = g.shape[0], X.shape[0], R.shape[0], len(H)
    out, D = np.zeros((k, 512)), np.zeros((k, 512))
    mult, touched = np.zeros(512, np.int64), np.empty((k * 512, 2), np.int64)
    marked = np.zeros((k, 512), np.bool_)
    C = np.empty((k, nR), np.int64)
    constant = k * nR * nH
    for i in range(N):
        s = 0.
        for o in range(k):
            for r in range(nR):
                c = 0
                for j in range(R.shape[1]):
                    c += g[o, X[i, R[r, j]]]
                C[o, r] = c
        for q in range(len(V)):
            f, sign = V[q, 0], V[q, 1]
            if f == constant:
                s += sign
            else:
                r, h = f // nH, f % nH
                s += sign if C[r // nR, r % nR] >= H[h] else -sign
        n = 0
        for q in range(len(V)):
            f, sign = V[q, 0], V[q, 1]
            if f == constant:
                continue
            r, t = f // nH, H[f % nH]
            o, r = r // nR, r % nR
            c = C[o, r]
            for j in range(R.shape[1]):
                mult[X[i, R[r, j]]] += 1
            for j in range(R.shape[1]):
                e = X[i, R[r, j]]
                if mult[e] == 0:
                    continue
                new = c - mult[e] if g[o, e] else c + mult[e]
                mult[e] = 0
                if (new >= t) != (c >= t):
                    D[o, e] += 2 * sign if new >= t else -2 * sign
                    if not marked[o, e]:
                        marked[o, e] = True; touched[n, 0] = o; touched[n, 1] = e; n += 1
        base = np.log1p(np.exp(-beta * y[i] * s))
        for a in range(n):
            o, e = touched[a]
            out[o, e] += np.log1p(np.exp(-beta * y[i] * (s + D[o, e]))) - base
            D[o, e] = 0; marked[o, e] = False
    return out


@njit(cache=True)
def effects_place(g, X, y, w, constant, table, middle, out):
    """The same numbers as `effects` for the form 'place', faster: w (k, 144) whole votes, table[middle + m] the loss at margin m"""
    k, P = w.shape
    D, seen, codes = np.zeros((k, 512), np.int64), np.zeros(512, np.bool_), np.empty(P, np.int64)
    out[:] = 0
    for i in range(X.shape[0]):
        n, s = 0, constant
        for p in range(P):
            e = X[i, p]
            if not seen[e]:
                seen[e] = True; codes[n] = e; n += 1
        for o in range(k):
            for p in range(P):
                D[o, X[i, p]] += w[o, p]
            for a in range(n):
                s += D[o, codes[a]] if g[o, codes[a]] else -D[o, codes[a]]
        base = table[middle + y[i] * s]
        for o in range(k):
            for a in range(n):
                e = codes[a]
                d = D[o, e]
                if d:
                    out[o, e] += table[middle + y[i] * (s - 2 * d if g[o, e] else s + 2 * d)] - base
                    D[o, e] = 0
        for a in range(n):
            seen[codes[a]] = False


def as_weights(v, k):
    """votes of the form 'place' -> (k, 144) whole numbers and the constant"""
    w = np.zeros(k * 144 + 1, np.int64); np.add.at(w, v[:, 0], v[:, 1])
    return w[:-1].reshape(k, 144), int(w[-1])


def learn(sets, k, how, rng, K=16, beta=.5, rounds=12, rule='sum', price=0., most=64, fresh=False, few=0, average=False, fill=0, g=None, log=None):
    """sets: [(X, y)] one per task. -> g (k, 512). Rounds of: every F_t anew from the present g, then changes of g one at a
    time, the best first, all effects exact and computed again after each change.
    fresh: F_t is learned on one half of the images and g judged on the other; the halves are drawn anew each round;
    few: that many images for F_t instead of half.
    average: the result is, entry by entry, the value held in most of the later half of the rounds.
    fill: entries whose window occurs fewer times than this in the learning images copy most of their 9 neighbours.
    rule 'sum' | 'votes' (tasks helped minus tasks hurt; ties by the sum) | 'half' (best for a random half of the tasks,
    made if it also lowers the loss of the other half)"""
    R, H = form(how)
    g = rng.integers(0, 2, (k, 512)) if g is None else g.copy()
    old = [None] * len(sets)
    held = np.zeros(g.shape)
    for t in range(rounds):
        judged, V = [], []
        for j, (X, y) in enumerate(sets):
            if fresh:
                p = rng.permutation(len(y)); m = few or len(y) // 2; a, b = p[:m], p[m:]
            else:
                a = b = slice(None)
            V.append(fit_dense(features(g, X[a], R, H), y[a], -K, beta) if K < 0 else fit(features(g, X[a], R, H), y[a], K, beta, None if fresh else old[j], sweeps=3))
            judged.append((X[b], y[b]))
        old = V
        n = 0
        while n < most:
            if how == 'place':
                if n == 0:
                    W = [as_weights(v, k) for v in V]
                    middle = max(3 * (int(np.abs(w).sum()) + abs(c)) for w, c in W)
                    table = loss(np.arange(-middle, middle + 1), beta); E = np.empty((len(sets), k, 512))
                for j, (X, y) in enumerate(judged):
                    effects_place(g, X, y, *W[j], table, middle, E[j])
            else:
                E = np.array([effects(g, X, y, v, R, H, beta) for (X, y), v in zip(judged, V)])
            if rule == 'half' and len(sets) > 1:
                p = rng.permutation(len(sets)); a, b = p[::2], p[1::2]
                A, Bs = E[a].sum(0), E[b].sum(0)
                order = [z for z in np.argsort(A.ravel()) if A.flat[z] < -price]
                pick = next((z for z in order if Bs.flat[z] < 0), None)
            elif rule == 'votes' and len(sets) > 1:
                w = (E < -1e-9).sum(0) - (E > 1e-9).sum(0) - E.sum(0) / (1 + np.abs(E.sum(0)))
                w = np.where(E.sum(0) < -price, w, -np.inf) if price else w
                pick = int(np.argmax(w)); pick = pick if w.flat[pick] >= 1 else None
            else:
                pick = int(np.argmin(E.sum(0))); pick = pick if E.sum(0).flat[pick] < -price - 1e-9 else None
            if pick is None:
                break
            g.flat[pick] ^= 1; n += 1
        if log is not None:
            log.append((n, float(np.mean([loss(y * (features(g, X, R, H)[:, v[:, 0]] * v[:, 1]).sum(1), beta).mean() for (X, y), v in zip(judged, V)]))))
        if t >= rounds // 2:
            held += 2 * g - 1
        if n == 0 and not fresh:
            break
    if average:
        g = np.where(held == 0, g, held > 0).astype(np.int64)
    if fill:
        seen = sum(np.bincount(X.ravel(), minlength=512) for X, _ in sets) >= fill
        near = np.arange(512)[:, None] ^ (1 << np.arange(9))
        while not seen.all():
            c = np.where(seen[near], 2 * g[:, near] - 1, 0).sum(2)      # (k, 512)
            now = ~seen & seen[near].any(1)
            g = np.where(now & (c != 0), c > 0, g).astype(np.int64)
            seen = seen | now
    return g


# ---------------------------------------------------------------- known functions, for comparison
def known(name, k):
    b = (np.arange(512)[:, None] >> np.arange(9)) & 1
    b = b.reshape(512, 3, 3)
    top, bottom, left, right = b[:, 0].sum(1), b[:, 2].sum(1), b[:, :, 0].sum(1), b[:, :, 2].sum(1)
    d1, d2 = b[:, 0, 1] + b[:, 0, 0] + b[:, 1, 0], b[:, 2, 1] + b[:, 2, 2] + b[:, 1, 2]
    a1, a2 = b[:, 0, 1] + b[:, 0, 2] + b[:, 1, 2], b[:, 2, 1] + b[:, 2, 0] + b[:, 1, 0]
    middle, total = b[:, 1, 1], b.sum((1, 2))
    row, col = b[:, 1].sum(1), b[:, :, 1].sum(1)
    sets = {'edges': [top > bottom, left > right, d1 > d2, a1 > a2],
            'edges2': [top >= bottom + 2, left >= right + 2, bottom >= top + 2, right >= left + 2],
            'lines': [2 * row > top + bottom + 1, 2 * col > left + right + 1, (b[:, 0, 0] + middle + b[:, 2, 2]) * 2 > total, (b[:, 0, 2] + middle + b[:, 2, 0]) * 2 > total],
            'average': [total >= 5, total >= 2, total >= 8, total >= 7],
            'middle': [middle, b[:, 0, 0], b[:, 2, 2], b[:, 0, 2]],
            'mixed': [middle, top > bottom, left > right, total >= 5]}
    return np.array(sets[name][:k]).astype(np.int64)


KNOWN = ('edges', 'edges2', 'lines', 'average', 'middle', 'mixed')


def new_error(g, trains, tests, how, K, beta):
    """F learned anew for each task with g fixed -> its errors. K < 0: the dense reader with W = -K"""
    R, H = form(how)
    read = (lambda B, y: fit_dense(B, y, -K, beta)) if K < 0 else (lambda B, y: fit(B, y, K, beta))
    return [error(features(g, X2, R, H), y2, read(features(g, X, R, H), y)) for (X, y), (X2, y2) in zip(trains, tests)]


def check():
    rng = np.random.default_rng(0)
    for how in ('place', 'pool'):
        R, H = form(how); worst = 0
        for trial in range(4):
            k = 1 + trial % 3
            g = rng.integers(0, 2, (k, 512))
            X = rng.choice(rng.integers(0, 512, 40), (30, 144)).astype(np.int16); y = rng.choice([-1, 1], 30)
            B = features(g, X, R, H); v = fit(B, y, 9, .4, sweeps=1 + trial)
            v[0] = B.shape[1] - 1, 1
            E = effects(g, X, y, v, R, H, .4)
            if how == 'place':
                w, c = as_weights(v, k); F = np.empty((k, 512)); effects_place(g, X, y, w, c, loss(np.arange(-99, 100), .4), 99, F)
                assert np.abs(E - F).max() < 1e-9
            total = lambda g: loss(y * (features(g, X, R, H)[:, v[:, 0]] * v[:, 1]).sum(1), .4).sum()
            for o in range(k):
                for e in range(512):
                    q = g.copy(); q[o, e] ^= 1
                    worst = max(worst, abs(total(q) - total(g) - E[o, e]))
        print(how, 'largest difference from brute force', worst, '| nonzero effects', int((abs(E) > 1e-9).sum()))
        assert worst < 1e-9
    # exchanging a vote is really the best exchange
    m = lambda v: loss(y * (B[:, v[:, 0]] * v[:, 1]).sum(1), .4).sum()
    v = fit(B, y, 5, .4, sweeps=50)
    best = min(m(np.r_[v[:q], [[j, s]], v[q + 1:]]) for q in range(5) for j in range(B.shape[1]) for s in (-1, 1))
    print('votes: loss', m(v), 'best single exchange', best); assert best > m(v) - 1e-5


if __name__ == '__main__':
    check()
