"""
Baselines for MNIST-1D, tuned with care: random forest, boosted trees, MLP, CNN, and logic gate networks
trained by relaxation (Petersen et al., arXiv 2210.08277, with convolutions arXiv 2411.04732).

  python batches/baselines.py tune LOG --model cnn --inputs bits --kind ordinary --examples 4000
  python batches/baselines.py final LOG --settings FILE
  python batches/baselines.py check

--inputs good: the bits that our circuits get now (input_bits.py), all thresholds from the examples trained on.

Run from `experiments/`. Tuning uses five folds of the training set of data seed 7 and never sees test data: all
settings on the first fold, the best ones on all five. `final` trains on whole training sets of other data seeds and
is the only mode that reads test sets. Every run is a line of LOG, and runs in the log are not repeated.
"""
import argparse
import json
import os
import sys
import time

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(v, '1')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from multiprocessing import get_context
from numba import njit

from scaling import mnist1d

GOOD = 'levels:16+slope:16:1,2,3+compare:16:2,3,4'
KINDS = ('ordinary', 'half-mirrored', 'shuffled')
TABLES = np.array([[t >> i & 1 for t in range(16)] for i in range(4)], np.float32)  # quadrant a + 2 b, as in scaling.py


# ---------------------------------------------------------------- data

def load(kind, n, seed, inputs):
    """(x, y, test x, test y) with examples as rows: 320 bits (bit b of number i is column 40 b + i) or 40 numbers"""
    if inputs == 'good':  # still numbers, changed as in discover_sharing.prepare. The bits are made when it is clear which examples are trained on
        from input_bits import curves
        x, y, xt, yt = curves(n, seed)
        if kind == 'shuffled':
            order = np.random.default_rng(0).permutation(40)
            x, xt = x[:, order], xt[:, order]
        if kind == 'half-mirrored':
            x[:, 20:], xt[:, 20:] = -x[:, 20:], -xt[:, 20:]
        return x, y, xt, yt
    X, Y, Xt, Yt = mnist1d(n, 8, seed)
    y, yt = Y.argmax(0), Yt.argmax(0)
    if inputs == 'bits':  # exactly the changes of discover_sharing.py
        if kind == 'shuffled':
            order = np.random.default_rng(0).permutation(40)
            X, Xt = (x.reshape(8, 40, -1)[:, order].reshape(320, -1) for x in (X, Xt))
        if kind == 'half-mirrored':
            for x in (X, Xt):
                x = x.reshape(8, 40, -1)
                x[:, 20:] = 1 - x[::-1, 20:]
        return X.T.astype(np.float32), y, Xt.T.astype(np.float32), yt
    from mnist1d.data import get_dataset_args, make_dataset
    args = get_dataset_args()
    args.num_samples, args.train_split, args.seed = n + 2000, n / (n + 2000), seed
    data = make_dataset(args)
    x, xt = data['x'], data['x_test']
    assert (data['y'] == y).all()
    m, s = x.mean(), x.std()
    if kind == 'shuffled':
        order = np.random.default_rng(0).permutation(40)
        x, xt = x[:, order], xt[:, order]
    x, xt = ((z - m) / s for z in (x, xt))
    if kind == 'half-mirrored':  # not (z > v) is -z >= -v: the bits upside down are the thresholds of the negative number
        for z in (x, xt):
            z[:, 20:] *= -1
    return x.astype(np.float32), y, xt.astype(np.float32), yt


def good_bits(x, others):
    """The good bits of the curves in `others`, thresholds from the curves x: bit b of place i is column 40 b + i. A filter stands at its middle, 0 where it does not fit"""
    from input_bits import encode
    out = []
    for groups in encode(GOOD, x, others):
        full = [np.pad(g, ((0, 0), (0, 0), ((40 - g.shape[2]) // 2, 40 - g.shape[2] - (40 - g.shape[2]) // 2))) for g in groups]
        out.append(np.concatenate(full).transpose(1, 0, 2).reshape(full[0].shape[1], -1).astype(np.float32))
    return out


# ---------------------------------------------------------------- logic gate network, relaxed

@njit(cache=True, fastmath=True)
def forward(d, A, B, K, t, V):
    """Row i of V is the probability that signal d + i is 1. Gate i has table t[K[i]]; K[i] < 0 is a fixed OR (maximum)"""
    for i in range(len(A)):
        a, b, v, k = V[A[i]], V[B[i]], V[d + i], K[i]
        if k < 0:
            for c in range(len(v)):
                v[c] = max(a[c], b[c])
            continue
        t0, ta, tb = t[k, 0], t[k, 1] - t[k, 0], t[k, 2] - t[k, 0]
        tab = t[k, 3] - t[k, 1] - tb
        for c in range(len(v)):
            v[c] = t0 + ta * a[c] + (tb + tab * a[c]) * b[c]


@njit(cache=True, fastmath=True)
def backward(d, A, B, K, t, V, G, dt):
    """G: slope of the loss with respect to every signal, filled in for the last layer. Adds the slopes of the tables to dt"""
    for i in range(len(A) - 1, -1, -1):
        a, b, g, k = V[A[i]], V[B[i]], G[d + i], K[i]
        ga, gb = G[A[i]], G[B[i]]
        if k < 0:
            for c in range(len(g)):
                m = np.float32(a[c] >= b[c])
                ga[c] += g[c] * m
                gb[c] += g[c] * (1 - m)
            continue
        ta, tb = t[k, 1] - t[k, 0], t[k, 2] - t[k, 0]
        tab = t[k, 3] - t[k, 1] - tb
        s = sa = sb = sab = np.float32(0)
        inner = A[i] >= d or B[i] >= d
        for c in range(len(g)):
            x = g[c] * a[c]
            s += g[c]
            sa += x
            sb += g[c] * b[c]
            sab += x * b[c]
        if inner:
            for c in range(len(g)):
                ga[c] += g[c] * (ta + tab * b[c])
                gb[c] += g[c] * (tb + tab * a[c])
        dt[k, 3] += sab
        dt[k, 1] += sa - sab
        dt[k, 2] += sb - sab
        dt[k, 0] += s - sa - sb + sab


@njit(cache=True, fastmath=True)
def mix(w, t, p):
    """Table of every gate as the average of the 16 tables with the softmax p of its row of w"""
    for k in range(len(w)):
        top, total = w[k].max(), np.float32(0)
        for j in range(16):
            p[k, j] = np.exp(w[k, j] - top)
            total += p[k, j]
        t[k] = 0
        for j in range(16):
            p[k, j] /= total
            for q in range(4):
                if j >> q & 1:
                    t[k, q] += p[k, j]


@njit(cache=True, fastmath=True)
def adam(w, p, t, dt, m, s, step, lr, wd):
    fm, fs = np.float32(1 / (1 - .9 ** step)), np.float32(1 / (1 - .999 ** step))
    for k in range(len(w)):
        mean = np.float32(0)
        for q in range(4):
            mean += dt[k, q] * t[k, q]
        for j in range(16):
            g = -mean
            for q in range(4):
                if j >> q & 1:
                    g += dt[k, q]
            g *= p[k, j]
            m[k, j] += np.float32(.1) * (g - m[k, j])
            s[k, j] += np.float32(.001) * (g * g - s[k, j])
            w[k, j] -= lr * (m[k, j] * fm / (np.sqrt(s[k, j] * fs) + np.float32(1e-8)) + wd * w[k, j])


def spread(rng, sources, n):
    """n picks from the sources, all used equally often"""
    return np.concatenate([rng.permutation(sources) for _ in range(-(-n // len(sources)))])[:n]


def pairs(rng, sources, n):
    a, b = spread(rng, sources, n), spread(rng, sources, n)
    for _ in range(20):
        same = np.flatnonzero(a == b)
        b[same] = rng.choice(sources, len(same))
    return a, b


def window_net(rng, width, depth, window=16, stride=2, shared=1, skip=0):
    """
    The shape of our circuits: at each position width x depth gates look at a window, and the last layer votes.
    shared: same gates and wires at all positions (a convolution), otherwise each position has its own.
    skip: this share of the wires reads any signal below instead of the last layer. Returns (A, B, K, class of the last gates)
    """
    starts = list(range(0, 41 - window, stride))
    P, d, A, B, K = len(starts), 320, [], [], []
    def pattern():
        a, b = [], []
        for l in range(depth):  # 0 .. 8 window - 1 are the inputs, then the gates
            below = np.arange(8 * window + l * width)
            x = pairs(rng, below if l == 0 else below[-width:], width)
            for z, out in zip(x, (a, b)):
                out.append(np.where(rng.random(width) < skip, rng.integers(0, len(below), width), z))
        return np.array(a), np.array(b)  # layer, gate
    nets = [pattern()] * P if shared else [pattern() for _ in starts]
    for l in range(depth):
        for p, s in enumerate(starts):
            where = np.concatenate([(np.arange(8)[:, None] * 40 + s + np.arange(window)).ravel()] + [d + (m * P + p) * width + np.arange(width) for m in range(depth)])
            A.append(where[nets[p][0][l]])
            B.append(where[nets[p][1][l]])
            K.append(np.arange(width) + width * (l if shared else l * P + p))
    votes = width // 10
    group = np.where(np.arange(width) < 10 * votes, np.arange(width) // votes, -1)
    return np.concatenate(A), np.concatenate(B), np.concatenate(K), np.tile(group, P)


def tree_net(rng, channels, tree=3, field=5, head=(4000, 2000), grow=2, blocks=3, pool=1, tied=0, bits=8):
    """
    The convolutional network of arXiv 2411.04732 on a line: trees of gates that see two channels, OR of neighbours, then
    random layers. tied (not in the paper): the last block has no OR, and the random layers are the same at each of its
    positions, with all votes added up, as the votes of our circuits are. bits: input bits per place
    """
    A, B, K, at, k = [], [], [], 40 * bits, 0
    def add(a, b, ks):
        nonlocal at
        A.append(a.ravel()), B.append(b.ravel()), K.append(ks.ravel())
        at += a.size
        return np.arange(at - a.size, at).reshape(a.shape)
    x = np.arange(40 * bits).reshape(bits, 40)  # channel, position
    for block in range(blocks):
        n, c, f = channels * grow ** block, len(x), min(field, x.shape[1])
        last = tied and block == blocks - 1
        if pool and not last and (x.shape[1] - f + 1) % 2 and x.shape[1] - f + 1 > 1:
            f = max(1, f - 1)
        P, leaves = x.shape[1] - f + 1, 2 ** tree
        two = np.stack([spread(rng, np.arange(c), n), spread(rng, np.arange(c), n)], 1)
        cells = np.stack([rng.permutation(np.resize(rng.permutation(2 * f), max(leaves, 2 * f)))[:leaves] for _ in range(n)])
        chan, off = np.take_along_axis(two, cells // f, 1), cells % f
        h = x[chan[:, :, None], off[:, :, None] + np.arange(P)]  # tree, leaf, position
        while h.shape[1] > 1:
            half = h.shape[1] // 2
            ks = k + np.arange(n * half).reshape(n, half, 1) + np.zeros(P, int)
            h, k = add(h[:, ::2], h[:, 1::2], ks), k + n * half
        x = h[:, 0]
        if pool and P > 1 and not last:
            x = add(x[:, ::2], x[:, 1::2], -1 - (block * 10 ** 6 + np.arange(n)[:, None] + np.zeros(P // 2, int)))
    x = x if tied else x.reshape(-1, 1)
    for n in head:
        a, b = pairs(rng, np.arange(len(x)), n)
        x, k = add(x[a], x[b], k + np.arange(n)[:, None] + np.zeros(x.shape[1], int)), k + n
    votes = len(x) // 10
    group = np.where(np.arange(len(x)) < 10 * votes, np.arange(len(x)) // votes, -1)
    return np.concatenate(A), np.concatenate(B), np.concatenate(K), np.repeat(group, x.shape[1])


def used(d, A, B, K, T, group):
    """Gates that the votes depend on: (all, without constants, wires and inverters) by place, and the same two with shared gates counted once"""
    live = np.zeros(d + len(A), bool)
    live[len(live) - len(group):] = group >= 0
    for i in range(len(A) - 1, -1, -1):
        if live[d + i]:
            t = T[K[i]] if K[i] >= 0 else 14
            live[A[i]] |= (t >> 1 & 5) != (t & 5)
            live[B[i]] |= (t >> 2 & 3) != (t & 3)
    live = live[d:]
    real = live & ((K < 0) | ~np.isin(T[np.maximum(K, 0)], (0, 15, 10, 5, 12, 3)))
    return int(live.sum()), int(real.sum()), len(np.unique(K[live])), len(np.unique(K[real]))


class Gates:
    def __init__(self, net, seed, start='pass', z=5., d=320):
        rng = np.random.default_rng(seed)
        self.d, (self.A, self.B, self.K, self.group) = d, net(rng)
        self.sharp, self.w = 1., np.zeros((self.K.max() + 1, 16), np.float32) if start == 'pass' else rng.normal(size=(self.K.max() + 1, 16)).astype(np.float32)
        if start == 'pass':
            self.w[:, 10] = z  # table 10 is 'a', the residual start of the second paper
        self.member = np.equal.outer(np.arange(10), self.group).astype(np.float32)

    def table(self, hard):
        t, p = np.empty((len(self.w), 4), np.float32), np.empty_like(self.w)
        mix(self.w * np.float32(self.sharp), t, p)
        return TABLES[:, self.w.argmax(1)].T.copy() if hard else t

    def counts(self, X, hard):
        """Votes per class (class, example), with one gate per place if hard"""
        t, out = self.table(hard), []
        for x in np.array_split(X, -(-len(X) // 256)):
            V = np.empty((self.d + len(self.A), len(x)), np.float32)
            V[:self.d] = x.T
            forward(self.d, self.A, self.B, self.K, t, V)
            out.append(self.member @ V[-len(self.group):])
        return np.concatenate(out, 1)

    def fit(self, X, y, seed, steps, tau, lr=.01, wd=0., batch=128, decay=1, noise=0., flip=0., sharp=1., watch=None):
        """
        tau: temperature in units of sqrt(votes per class). noise: Gumbel noise on the choice of gates. flip: share of input
        bits flipped. sharp: the softmax over the 16 gates grows sharper up to this factor, so that little changes when the
        gates are made discrete (not in the papers; 1 is their method)
        """
        rng, w, self.sharp = np.random.default_rng(seed + 1000), self.w, sharp
        t, p, dt, m, s = np.empty((len(w), 4), np.float32), np.empty_like(w), np.empty((len(w), 4), np.float32), np.zeros_like(w), np.zeros_like(w)
        V, G = np.empty((2, self.d + len(self.A), batch), np.float32)
        n, scale, order = len(self.group), 1 / (tau * (self.group == 0).sum() ** .5), np.empty(0, int)
        for step in range(steps):
            if len(order) < batch:
                order = np.concatenate([order, rng.permutation(len(X))])
            pick, order = order[:batch], order[batch:]
            x = X[pick].T
            V[:self.d] = np.abs(x - (rng.random(x.shape) < flip)) if flip else x
            u = w - np.float32(noise) * np.log(rng.standard_exponential(w.shape, np.float32) + np.float32(1e-12)) if noise else w
            mix(u * np.float32(sharp ** min(1., step / steps / .8)) if sharp != 1 else u, t, p)
            forward(self.d, self.A, self.B, self.K, t, V)
            Z = self.member @ V[-n:] * scale
            q = np.exp(Z - Z.max(0))
            q /= q.sum(0)
            q[y[pick], np.arange(batch)] -= 1
            G[:-n], dt[:] = 0, 0
            G[-n:] = self.member.T @ (q * scale / batch).astype(np.float32)
            backward(self.d, self.A, self.B, self.K, t, V, G, dt)
            f = step / steps
            adam(w, p, t, dt, m, s, step + 1, np.float32(lr * (.5 + .5 * np.cos(np.pi * f) if decay else 1)), np.float32(wd))
            if watch and (step + 1) % (steps // 5) == 0:
                watch(step + 1)


# ---------------------------------------------------------------- one run

def nn_model(kind, c, s):
    import torch
    from torch import nn
    drop, body = s.get('drop', 0), []
    if kind == 'mlp':
        width = c * 40
        for _ in range(s['depth']):
            body += [nn.Linear(width, s['width'])] + [nn.BatchNorm1d(s['width'])] * s.get('norm', 0) + [nn.ReLU(), nn.Dropout(drop)]
            width = s['width']
        return nn.Sequential(nn.Flatten(), *body, nn.Linear(width, 10))
    w, k, length = s['width'], s['kernel'], 40
    for l in range(s['depth']):  # three layers halve the length, spread over the depth
        half = l * 3 // s['depth'] != (l - 1) * 3 // s['depth']
        body += [nn.Conv1d(c if l == 0 else w, w, k, 1 + half, k // 2)] + [nn.BatchNorm1d(w)] * s['norm'] + [nn.ReLU()] + [nn.Dropout(s['drop_conv'])] * (s.get('drop_conv', 0) > 0)
        length = -(-length // (1 + half))
    return nn.Sequential(*body, *([nn.AdaptiveAvgPool1d(1), nn.Flatten()] if s['mean'] else [nn.Flatten()]), nn.Dropout(drop), nn.Linear(w * (1 if s['mean'] else length), 10))


def train_nn(kind, s, seed, x, y, xt, bits):
    import torch
    torch.set_num_threads(1), torch.manual_seed(seed)
    x, xt = (torch.tensor(z).reshape(len(z), -1, 40) for z in (x, xt))
    y, m = torch.tensor(y), nn_model(kind, x.shape[1], s)
    o, size, epochs = torch.optim.AdamW(m.parameters(), s['lr'], weight_decay=s['wd']), s.get('batch', 100), s['epochs']
    steps, step = epochs * -(-len(x) // size), 0
    for e in range(epochs):
        for i in torch.randperm(len(x)).split(size):
            f = step / steps
            for g in o.param_groups:
                g['lr'] = s['lr'] * min(1, f / .05 + .01) * (.5 + .5 * np.cos(np.pi * f))
            z, step = x[i], step + 1
            if len(z) == 1:
                continue
            if s.get('shift'):  # the variant with more data: every curve moves by up to `shift` numbers, the ends are repeated
                j = (torch.arange(40) + torch.randint(-s['shift'], s['shift'] + 1, (len(z), 1))).clamp(0, 39)
                z = z.gather(2, j[:, None].expand(z.shape))
            if s.get('noise'):  # and noise: a normal one for numbers, flips for bits
                z = (z - (torch.rand_like(z) < s['noise']).float()).abs() if bits else z + s['noise'] * torch.randn_like(z)
            o.zero_grad()
            torch.nn.functional.cross_entropy(m(z), y[i]).backward()
            o.step()
    m.eval()
    with torch.no_grad():
        return [torch.cat([m(z).argmax(1) for z in q.split(500)]).numpy() for q in (x, xt)], sum(p.numel() for p in m.parameters())


def run(job):
    """fold: 0 to 4 for tuning, -1 to train on everything and look at the test set"""
    model, inputs, kind, n, data, fold, seed, s = (job[k] for k in ('model', 'inputs', 'kind', 'examples', 'data', 'fold', 'seed', 'setting'))
    x, y, xt, yt = load(kind, n, data, inputs)
    if fold >= 0:
        order = np.random.default_rng(0).permutation(n)
        held = np.zeros(n, bool)
        held[order[fold * n // 5:(fold + 1) * n // 5]] = True
        x, y, xt, yt = x[~held], y[~held], x[held], y[held]
    if inputs == 'good':
        x, xt = good_bits(x, (x, xt))
    start, more = time.perf_counter(), {}
    wrong = lambda p, y: round(100 * float((p != y).mean()), 3)
    if model.startswith('gates'):
        s = dict(s)
        shape = {k: s.pop(k) for k in ('width', 'depth', 'window', 'stride', 'shared', 'skip', 'channels', 'tree', 'field', 'head', 'grow', 'blocks', 'pool', 'tied') if k in s}
        if 'channels' in shape:
            shape['bits'] = x.shape[1] // 40
        g = Gates(lambda rng: (tree_net if 'channels' in shape else window_net)(rng, **shape), seed, s.pop('start', 'pass'), s.pop('z', 5.), x.shape[1])
        track = []
        g.fit(x, y, seed, **s, watch=(lambda step: track.append(wrong(g.counts(xt, True).argmax(0), yt))) if fold >= 0 else None)
        seconds = time.perf_counter() - start
        train, test = (wrong(g.counts(z, True).argmax(0), q) for z, q in ((x, y), (xt, yt)))
        live, real, *distinct = used(x.shape[1], g.A, g.B, g.K, g.w.argmax(1), g.group)
        more = {'relaxed': wrong(g.counts(xt, False).argmax(0), yt), 'relaxed_train': wrong(g.counts(x, False).argmax(0), y), 'gates': len(g.A), 'types': len(g.w), 'used': live, 'used_real': real, 'used_types': distinct[0], 'real_types': distinct[1], 'track': track}
    elif model in ('forest', 'boosting'):
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        m = RandomForestClassifier(random_state=seed, **s) if model == 'forest' else HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **s)
        m.fit(x, y)
        seconds = time.perf_counter() - start
        train, test = wrong(m.predict(x), y), wrong(m.predict(xt), yt)
    else:
        (a, b), size = train_nn(model.split('+')[0], s, seed, x, y, xt, inputs != 'numbers')
        seconds, train, test, more = time.perf_counter() - start, wrong(a, y), wrong(b, yt), {'weights': size}
    return {**job, 'train': train, 'error': test, 'seconds': round(seconds, 1), **more}


def key(job):
    return json.dumps({k: job[k] for k in ('model', 'inputs', 'kind', 'examples', 'data', 'fold', 'seed', 'setting')}, sort_keys=True)


def read(log):
    return [json.loads(x) for x in open(log)] if os.path.exists(log) else []


def safe(job):
    try:
        return run(job)
    except Exception as e:
        return {**job, 'failed': repr(e)}


def run_all(jobs, log, workers):
    done, out = {key(r): r for r in read(log)}, []
    todo = [j for j in jobs if key(j) not in done]
    with get_context('spawn').Pool(workers, maxtasksperchild=20) as pool, open(log, 'a') as f:
        for r in pool.imap_unordered(safe, todo, chunksize=1):
            if 'failed' in r:
                print('FAILED', r, flush=True)
                continue
            f.write(json.dumps(r) + '\n')
            f.flush()
            done[key(r)] = r
    return [done[key(j)] for j in jobs if key(j) in done]


# ---------------------------------------------------------------- tuning

def candidates(model, inputs, kind, n, count, seed=0):
    """Settings to try: all of a small grid, or `count` random ones. Values must be plain numbers to fit in the log"""
    rng, pick = np.random.default_rng(seed), []
    if model == 'forest':
        return [dict(n_estimators=1000, max_features=f, min_samples_leaf=l) for f in (.02, .05, .1, .2, .4) for l in (1, 2, 4)]
    space = {
        'boosting': dict(learning_rate=[.03, .1, .2], max_iter=[100, 200, 400], max_leaf_nodes=[4, 8, 15, 31], l2_regularization=[0., 1., 10.], max_features=[.1, .3, 1.], min_samples_leaf=[5, 20, 50]),
        'mlp': dict(width=[128, 256, 512, 1024, 2048], depth=[1, 2, 3], norm=[0, 1], drop=[0., .2, .5, .7], wd=[1e-4, .01, .1, 1., 3.], lr=[3e-4, 1e-3, 3e-3], epochs=[30, 100]),
        'cnn': dict(width=[32, 64, 128], depth=[3, 4, 6], kernel=[3, 5, 7, 9], norm=[0, 1], mean=[0, 1], drop=[0., .3, .6], drop_conv=[0., .1, .2], wd=[1e-3, .03, .3, 1.], lr=[1e-3, 3e-3, 1e-2], epochs=[50, 120]),
    }[model]
    while len(pick) < count:
        s = {k: v[rng.integers(len(v))] for k, v in space.items()}
        if s not in pick:
            pick.append(s)
    return pick


def best(rows, least=5):
    """Mean error over the folds for settings with at least `least` runs, best first: (error, setting, runs)"""
    by = {}
    for r in rows:
        by.setdefault(json.dumps(r['setting'], sort_keys=True), []).append(r['error'])
    return sorted(((float(np.mean(v)), json.loads(k), len(v)) for k, v in by.items() if len(v) >= least), key=lambda x: x[0])


def tune(a):
    base = dict(model=a.model, inputs=a.inputs, kind=a.kind, examples=a.examples, data=7, seed=1)
    if a.settings:
        tries = json.load(open(a.settings))
    elif a.near:  # the best settings of another number of examples, those with all five folds first
        rows = [r for r in read(a.log) if r['examples'] == a.near and all(r[k] == base[k] for k in ('model', 'inputs', 'kind', 'data')) and r['fold'] >= 0]
        full = [s for _, s, _ in best(rows)]
        tries = (full + [s for _, s, _ in best([r for r in rows if r['fold'] == 0], 1) if s not in full])[:a.count]
    elif a.model == 'cnn+':  # noise and shifts on top of the best plain networks: a separate variant
        top = [s for _, s, _ in best([r for r in read(a.log) if r['model'] == 'cnn' and all(r[k] == base[k] for k in ('inputs', 'kind', 'examples')) and r['fold'] >= 0])[:1]]
        tries = [{**s, 'noise': q, 'shift': h} for s in top for q in ((0., .03) if a.inputs != 'numbers' else (0., .1)) for h in ((0, 1, 2, 4) if a.kind == 'ordinary' else (0,)) if q or h]
    else:
        tries = candidates(a.model, a.inputs, a.kind, a.examples, a.count)
    first = run_all([{**base, 'fold': 0, 'setting': s} for s in tries], a.log, a.workers)
    top = [s for _, s, _ in best(first, 1)[:a.keep]]
    for e, s, _ in best(run_all([{**base, 'fold': f, 'setting': s} for s in top for f in range(a.folds)], a.log, a.workers), a.folds)[:3]:
        print(a.model, a.inputs, a.kind, a.examples, f'| {e:.2f}', s, flush=True)


def check():
    """Slopes against differences, tied gates against a separate evaluation, and the changed data against each other"""
    rng = np.random.default_rng(0)
    X, y = rng.integers(0, 2, (16, 320)).astype(np.float32), rng.integers(0, 10, 16)
    for net in (lambda r: window_net(r, 40, 3, skip=.3), lambda r: window_net(r, 40, 3, shared=0), lambda r: tree_net(r, 8, head=(100, 60)), lambda r: tree_net(r, 8, head=(100, 60), tied=1)):
        g = Gates(net, 1, 'normal')
        assert (np.maximum(g.A, g.B) < 320 + np.arange(len(g.A))).all() and (g.A != g.B).mean() > .95
        def loss(t):
            V = np.empty((320 + len(g.A), 16), np.float32)
            V[:320] = X.T
            forward(320, g.A, g.B, g.K, t, V)
            Z = (g.member @ V[-len(g.group):]).astype(float)
            return V, Z, (np.log(np.exp(Z).sum(0)) - Z[y, np.arange(16)]).sum()
        t = g.table(False)
        V, Z, _ = loss(t)
        q = np.exp(Z) / np.exp(Z).sum(0)
        q[y, np.arange(16)] -= 1
        G, dt = np.zeros_like(V), np.zeros_like(t)
        G[-len(g.group):] = g.member.T @ q.astype(np.float32)
        backward(320, g.A, g.B, g.K, t, V, G, dt)
        seen, k = [], rng.integers(0, len(t), 60)
        for i in k:
            q = rng.integers(4)
            up, down = t.copy(), t.copy()
            up[i, q] += .01
            down[i, q] -= .01
            seen.append((dt[i, q], (loss(up)[2] - loss(down)[2]) / .02))
        seen = np.array(seen)
        assert np.abs(seen[:, 0] - seen[:, 1]).max() < .02 * np.abs(seen).max(), seen
        T, S = g.w.argmax(1), list(X.T.astype(int))
        for a, b, k in zip(g.A, g.B, g.K):
            S.append(S[a] | S[b] if k < 0 else T[k] >> (S[a] + 2 * S[b]) & 1)
        assert (g.counts(X, True) == g.member @ np.array(S[-len(g.group):])).all()
    for kind in KINDS:
        x, _, xt, _ = load(kind, 4000, 7, 'bits')
        z, _, zt, _ = load(kind, 4000, 7, 'numbers')
        for q, r in ((x, z), (xt, zt)):  # each bit must be a threshold of its number, the count of ones must rise with it
            q = q.reshape(-1, 8, 40).sum(1)
            for i in range(40):
                o = np.argsort(r[:, i])
                assert (np.diff(q[o, i]) <= 0).all() or (np.diff(q[o, i]) >= 0).all(), (kind, i)
                assert np.diff(q[o, i]).sum() > 0
    # the good bits hold the same windows as our circuits see, and depend on nothing but the training curves and the curve itself
    from argparse import Namespace
    from discover_sharing import prepare
    from input_bits import encode
    for kind in KINDS:
        x, y, xt, yt = load(kind, 600, 7, 'good')
        F, Ft = good_bits(x, (x, xt))
        W, z, Wt, zt = prepare(Namespace(examples=600, data=7, shuffled=kind == 'shuffled', half_shuffled=False, half_mirrored=kind == 'half-mirrored', flip=0, window=8, stride=1, encoding=GOOD))
        assert (y == z).all() and (yt == zt).all() and (good_bits(x, (xt[:1],))[0] == Ft[:1]).all()
        widths = [41 - g.shape[2] for g in encode(GOOD, x, (x[:1],))[0]]
        assert F.shape[1] == 40 * 16 * len(widths)
        for f, w in ((F, W), (Ft, Wt)):
            f, row = f.reshape(len(f), -1, 40), 0
            for j, width in enumerate(widths):
                for b in range(16):
                    for o in range(9 - width):
                        assert (w[row] == f[:, 16 * j + b, (width - 1) // 2 + o:][:, :33]).all(), (kind, width, b, o)
                        row += 1
            assert row == len(w)
    print('slopes, discrete evaluation and data are right')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'tune', 'final'])
    p.add_argument('log', nargs='?')
    p.add_argument('--model', choices=['forest', 'boosting', 'mlp', 'cnn', 'cnn+', 'gates', 'gates+'], default='cnn')
    p.add_argument('--inputs', choices=['bits', 'numbers', 'good'], default='bits')
    p.add_argument('--kind', choices=KINDS, default='ordinary')
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--count', type=int, default=40, help='random settings to try')
    p.add_argument('--keep', type=int, default=6, help='settings that get all five folds')
    p.add_argument('--folds', type=int, default=5, help='and how many folds these get')
    p.add_argument('--near', type=int, default=0, help='try the best --count settings found with this many examples')
    p.add_argument('--settings', help='tune: a list of settings to try. final: a list of jobs without data, fold and seed')
    p.add_argument('--data', type=int, nargs='*', default=[50, 53])
    p.add_argument('--seeds', type=int, nargs='*', default=[1, 2, 3])
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    if a.mode == 'check':
        check()
    elif a.mode == 'tune':
        tune(a)
    else:
        run_all([{**j, 'data': d, 'fold': -1, 'seed': s} for j in json.load(open(a.settings)) for d in a.data for s in a.seeds], a.log, a.workers)
