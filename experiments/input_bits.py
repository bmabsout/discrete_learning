"""
How should real numbers be given to a circuit as bits?

So far every number of MNIST-1D became 8 bits, x > quantile. Here other encodings are compared with
one circuit that is applied at every window (shared_scaling.py), and with other learners on the same
bits. Every encoding is computed from the training curves only and is the same at all positions.

Fixed encodings are sums of parts, joined with +. All but the codes are threshold units w.x > t:
  levels:8         x_i > t, t at 8 quantiles of the numbers
  binary:4 gray:4  number of the quantile interval (16 of them) as a binary or Gray code
  compare:4:1,2,4  x_(i+lag) - x_i > t for these lags, t at 4 quantiles of the difference
  mean:4:3,5       averages of 3 and of 5 neighbours, 4 thresholds each
  slope:4:2,3      average of 2 (3) numbers minus the average of the 2 (3) before
  bend:4:1,2       x_(i-lag) - 2 x_i + x_(i+lag)
  random:64:5:3    64 units, each 3 random numbers within 5 neighbours with random weights, t a random quantile
A unit never looks outside the window of the circuit: a filter of width r has 17 - r places in a window of 16.

Free units (--free 32:7:3) are the pool taken to its end. The inputs of the circuit are slots. When a gate
looks for a new wire it may also draw 32 fresh threshold units (3 numbers within 7 neighbours), and for each
the best of 64 thresholds is found with one histogram of the effects, for the price of one or two wires. A
chosen unit is put in an unused slot. With --change some of the fresh units are small changes of one in use.
The loss is still only allowed to go down, and the effects are the exact ones.

  python input_bits.py check
  python input_bits.py circuit --encoding levels:8 --gates 512 --pick 4 --steps 3000 --data 7
  python input_bits.py circuit --encoding levels:8 --free 32:7:3 --gates 512 --pick 4 --steps 3000 --data 7
  python input_bits.py cnn --encoding real --data 7          (needs torch; also: window, forest)
"""
import argparse
import time

import numpy as np
from numba import get_num_threads, njit

from discover_sharing import TABLES, quadrants, swap
from scaling import Circuit, forward, liveness, mnist1d
from shared_scaling import counts, effects, pool, softmax, windows

LENGTH = 40


def curves(examples, seed):
    """The numbers behind scaling.mnist1d: training curves, classes, test curves, classes"""
    from mnist1d.data import get_dataset_args, make_dataset
    args = get_dataset_args()
    args.num_samples, args.train_split, args.seed = examples + 2000, examples / (examples + 2000), seed
    data = make_dataset(args)
    return data['x'].astype(np.float32), data['y'], data['x_test'].astype(np.float32), data['y_test']


def slide(x, w):
    """Values of the filter w at all places where it fits: (examples, 41 - width)"""
    return np.lib.stride_tricks.sliding_window_view(x, len(w), 1) @ np.asarray(w, np.float32)


def filters(name, arg):
    if name == 'levels':
        return [[1.]]
    sizes = [int(s) for s in arg.split(',')]
    if name == 'compare':
        return [[-1.] + [0.] * (s - 1) + [1.] for s in sizes]
    if name == 'mean':
        return [[1 / s] * s for s in sizes]
    if name == 'slope':
        return [[-1 / s] * s + [1 / s] * s for s in sizes]
    if name == 'bend':
        return [[1.] + [0.] * (s - 1) + [-2.] + [0.] * (s - 1) + [1.] for s in sizes]
    raise ValueError(name)


def random_filter(rng, width, count):
    """`count` random numbers within `width` neighbours, weights of length 1. Weights near a difference are as likely as others"""
    w = np.zeros(width, np.float32)
    w[rng.choice(width, count, replace=False)] = rng.normal(size=count)
    return w / np.sqrt((w ** 2).sum())


def encode(encoding, x, others):
    """
    List of groups of bits for each of the arrays in `others`, all thresholds from the training curves x.
    A group is (channels, examples, places), places = 41 - width of the filter.
    """
    out = [[] for _ in others]
    for part in encoding.split('+'):
        name, *args = part.split(':')
        n = int(args[0])
        if name in ('binary', 'gray'):
            levels = np.quantile(x, np.arange(1, 2 ** n) / 2 ** n)
            for o, z in zip(out, others):
                k = np.searchsorted(levels, z)
                k = k ^ (k >> 1) if name == 'gray' else k
                o.append(np.stack([k >> b & 1 for b in range(n)]).astype(np.uint8))
        elif name == 'random':
            rng = np.random.default_rng(12345)  # the pool belongs to the encoding, not to the run
            units = []
            for _ in range(n):
                w = random_filter(rng, int(args[1]), int(args[2]))
                units.append((w, np.quantile(slide(x, w), rng.random())))
            for o, z in zip(out, others):
                o.append(np.stack([slide(z, w) > t for w, t in units]).astype(np.uint8))
        else:
            for w in filters(name, args[1] if len(args) > 1 else ''):
                levels = np.quantile(slide(x, w), np.arange(1, n + 1) / (n + 1))
                for o, z in zip(out, others):
                    v = slide(z, w)
                    o.append(np.stack([v > t for t in levels]).astype(np.uint8))
    return out


def window_bits(groups, window, stride):
    """(inputs of the circuit, examples x positions), as shared_scaling.windows does it for the old bits"""
    P, rows = len(range(0, LENGTH + 1 - window, stride)), []
    for g in groups:
        width = LENGTH + 1 - g.shape[2]
        at = np.arange(window - width + 1)[:, None] + stride * np.arange(P)  # (offset, position)
        rows.append(g[:, :, at].transpose(0, 2, 1, 3).reshape(len(g) * len(at), -1))
    return np.ascontiguousarray(np.concatenate(rows)), P


@njit(cache=True, fastmath=True)
def histogram(b, o, q, bins, out):
    """Sum of q in every bin, for o = 0 and 1"""
    out[:] = 0
    for c in range(len(q)):
        out[2 * b[c] + o[c]] += q[c]


@njit(cache=True, fastmath=True)
def unit_values(x, places, weights, stride, P, v):
    """v[case] = sum of weights times the numbers at these places of the window. Returns the range"""
    lo, hi, i = np.float32(1e30), np.float32(-1e30), 0
    for e in range(len(x)):
        for p in range(P):
            s = np.float32(0)
            for k in range(len(places)):
                s += weights[k] * x[e, places[k] + stride * p]
            v[i] = s
            lo, hi, i = min(lo, s), max(hi, s), i + 1
    return lo, hi


@njit(cache=True, fastmath=True)
def to_bins(v, lo, hi, bins, b):
    f = np.float32(bins) / (hi - lo + np.float32(1e-6))
    for c in range(len(v)):
        b[c] = min(bins - 1, np.int64((v[c] - lo) * f))


class Free:
    """Threshold units in the slots of the inputs: place, weights and threshold of each"""

    def __init__(self, x, slots, first, window, stride, P, spec, change, rng):
        self.x, self.window, self.stride, self.P, self.first, self.change = x, window, stride, P, first, change
        self.draws, self.width, self.count = (int(s) for s in spec.split(':'))
        self.unit = [None] * slots  # slots before `first` hold fixed bits
        self.v, self.b, self.h = np.empty(len(x) * P, np.float32), np.empty(len(x) * P, np.int64), np.empty(128, np.float32)
        for s in range(first, slots):
            places, w = self.draw(rng)
            unit_values(x, places, w, stride, P, self.v)
            self.unit[s] = places, w, np.float32(rng.choice(self.v))

    def draw(self, rng, near=None):
        if near is not None:  # a small change of a unit in use
            places, w, _ = near
            places, w = places.copy(), w + rng.normal(size=len(w)).astype(np.float32) * np.float32(10 ** rng.uniform(-2, -.3))
            if rng.random() < .3:  # one number is replaced by another close to it
                i, new = rng.integers(len(w)), places[rng.integers(len(w))] + rng.integers(-2, 3)
                if 0 <= new < self.window and new not in places:
                    places[i] = new
        else:
            k = rng.integers(1, self.count + 1)  # also single numbers and pairs
            places = rng.integers(0, self.window - self.width + 1) + rng.choice(self.width, k, replace=False)
            w = rng.normal(size=k).astype(np.float32)
            if k == 2 and rng.random() < .5:
                w[:] = 1, -1  # an exact comparison
        return places, (w / np.sqrt((w ** 2).sum())).astype(np.float32)

    def bits(self, unit, x=None):
        x = self.x if x is None else x
        v = self.v if x is self.x else np.empty(len(x) * self.P, np.float32)
        unit_values(x, unit[0], unit[1], self.stride, self.P, v)
        return (v > unit[2]).astype(np.uint8)

    def best(self, o, q, rng, h, near):
        """(gain with noise, gain, unit, table) of the best fresh unit, the other wire being o"""
        top = (-np.inf, 0., None, 0)
        for i in range(self.draws):
            old = near[rng.integers(len(near))] if len(near) and rng.random() < self.change else None
            places, w = self.draw(rng, old)
            lo, hi = unit_values(self.x, places, w, self.stride, self.P, self.v)
            to_bins(self.v, lo, hi, 64, self.b)
            histogram(self.b, o, q, 64, self.h)
            below = np.cumsum(self.h.reshape(64, 2), 0)[:-1]  # unit is 0 up to this bin
            above = self.h.reshape(64, 2).sum(0) - below
            Q = np.stack([below[:, 0], above[:, 0], below[:, 1], above[:, 1]], 1)  # quadrant unit + 2 o
            value = np.maximum(Q, 0).sum(1)
            j = value.argmax()
            noisy = value[j] + h * rng.gumbel()
            if noisy > top[0]:
                top = noisy, value[j], (places, w, np.float32(lo + (hi - lo) * (j + 1) / 64)), int((Q[j] > 0) @ [1, 2, 4, 8])
        return top


def learn(c, X, y, P, rng, steps, pick, wires=128, inputs=-1., free=None, heat=.3, sharp0=.03, sharp=1., single=False, watch=None):
    """
    The descent of shared_scaling.learn with `pick` gates per step, but with a choice of how candidate wires are
    drawn: inputs < 0 uniformly from all signals of earlier layers, otherwise this share from the inputs and the
    rest from gates. free: draw fresh threshold units too. X is changed if free units are used
    """
    d, at, K, J, votes, C = c.d, c.at, c.K, c.J, c.votes, X.shape[1]
    V, S, live = np.zeros((at[-1], C), np.uint8), np.zeros((J, C), np.int16), np.zeros(at[-1], bool)
    V[:d] = X
    Z, prob, q = np.zeros((J, C // P), np.int64), np.zeros((J, C // P), np.float32), np.zeros((K, C), np.float32)
    n = get_num_threads()
    D, moved, queue, shift = np.zeros((n, at[-1], C), np.uint8), np.zeros((n, at[-1]), np.uint8), np.zeros((n, at[-1]), np.int64), np.zeros((n, J, C), np.int16)

    def draw(n, below):
        if inputs < 0 or below == d:
            return rng.integers(0, below, n)
        return np.where(rng.random(n) < inputs, rng.integers(0, d, n), rng.integers(d, below, n))
    for step in range(steps):
        f = step / steps
        scale = np.float32(sharp0 * (sharp / sharp0) ** min(1., f / .8) / (votes * P) ** .5)
        h = heat * 2 * scale * max(0., 1 - f / .8)
        liveness(d, at, c.A, c.B, c.T, live)
        dead = np.flatnonzero(~live[d:])
        c.A[dead], c.B[dead], c.T[dead] = [draw(1, b)[0] for b in c.below[dead]], [draw(1, b)[0] for b in c.below[dead]], rng.integers(1, 15, len(dead))
        forward(d, at, c.A, c.B, c.T, V, votes, S)
        pool(S, P, Z)
        before = softmax(Z, y, scale, prob)
        gates = rng.choice(np.flatnonzero(live[d:]), min(pick, int(live[d:].sum())), replace=False)
        todo = np.zeros_like(live)
        todo[d + gates] = True
        effects(d, at, c.A, c.B, c.T, V, live, todo, votes, P, prob, y, scale, D, moved, queue, shift, q)
        plans = []
        if free:
            read = np.zeros(d, bool)
            read[c.A[c.A < d]] = read[c.B[c.B < d]] = True
            slots = list(rng.permutation(np.arange(free.first, d)[~read[free.first:]]))
            near = [free.unit[s] for s in np.flatnonzero(live[:d]) if s >= free.first]
        for g in gates:
            side = rng.integers(2)
            now, other = (c.A[g], c.B[g]) if side == 0 else (c.B[g], c.A[g])
            cand = np.concatenate([[now], draw(wires, c.below[g])])
            Q = quadrants(V, cand, V[other], q[g])
            t = c.T[g] if side == 0 else swap(c.T[g])
            was = (Q[0] @ TABLES)[t]
            value = np.maximum(Q, 0).sum(1)
            noisy = value + h * rng.gumbel(size=len(cand))
            s = noisy.argmax()
            gain, wire, table = value[s], cand[s], int((Q[s] > 0) @ [1, 2, 4, 8])
            top = noisy[s]
            if free and slots:
                new = free.best(V[other], q[g], rng, h, near)
                if new[0] > top:
                    top, gain, table = new[0], new[1], new[3]
                    wire = slots.pop()
                    free.unit[wire] = new[2]
                    V[wire] = free.bits(new[2])
            if top > was:
                plans.append((top - was, g, side, wire, table))
        plans.sort(key=lambda p: -p[0])
        def change(some):
            old = c.A.copy(), c.B.copy(), c.T.copy()
            for _, g, side, wire, table in some:
                (c.A if side == 0 else c.B)[g] = wire
                c.T[g] = table if side == 0 else swap(table)
            forward(d, at, c.A, c.B, c.T, V, votes, S)
            pool(S, P, Z)
            return softmax(Z, y, scale, prob), old
        done, few, limit = False, plans, before + h
        while few:  # all together, then the better half, ...
            now, old = change(few)
            if now <= limit:
                done = True
                break
            c.A[:], c.B[:], c.T[:] = old
            few = few[:len(few) // 2] if not single else []
        if single and not done:  # together they overshoot: one after the other, each only if it helps
            for plan in plans:
                now, old = change([plan])
                if now <= limit:
                    limit = now + h
                else:
                    c.A[:], c.B[:], c.T[:] = old
        if watch:
            watch(step, V)
    return liveness(d, at, c.A, c.B, c.T, live)


def circuit(a, seed):
    """One run: train error, test error, gates in use, input bits, input bits in use, seconds. With --keep the units in use are saved for the other learners"""
    x, y, xt, yt = curves(a.examples, a.data)
    rng, start = np.random.default_rng(seed), time.perf_counter()
    P = len(range(0, LENGTH + 1 - a.window, a.stride))
    groups = encode(a.encoding, x, (x, xt)) if a.encoding != 'none' else ([], [])
    W, Wt = (window_bits(g, a.window, a.stride)[0] if g else np.zeros((0, len(z) * P), np.uint8) for g, z in zip(groups, (x, xt)))
    free, first = None, len(W)
    if a.free:
        free = Free(x, first + a.slots, first, a.window, a.stride, P, a.free, a.change, rng)
        W = np.concatenate([W, np.stack([free.bits(u) for u in free.unit[first:]])])
    c = Circuit(len(W), 10, a.gates // a.depth, a.depth, rng)
    if a.old:
        from shared_scaling import learn as learn_old
        size = learn_old(c, W, y, P, rng, a.steps, a.wires, pick=a.pick)
    else:
        size = learn(c, W, y, P, rng, a.steps, a.pick, a.wires, a.inputs, free, sharp0=a.sharp0, sharp=a.sharp, single=a.single)
    seconds = time.perf_counter() - start
    if free:
        for s in range(first, len(W)):
            W[s] = free.bits(free.unit[s])
        Wt = np.concatenate([Wt, np.stack([free.bits(u, xt) for u in free.unit[first:]])])
    live = np.zeros(c.at[-1], bool)
    liveness(c.d, c.at, c.A, c.B, c.T, live)
    if a.keep:  # as filters, so that they can be applied at every place of the curve like the other encodings
        import pickle
        used = [free.unit[s] for s in range(first, len(W)) if live[s]]
        with open(f'{a.keep}.{seed}', 'wb') as f:
            pickle.dump([(np.bincount(places - places.min(), w).astype(np.float32), t) for places, w, t in used], f)
    bad = [100 * float((counts(c, w, P).argmax(0) != z).mean()) for w, z in ((W, y), (Wt, yt))]
    return [*bad, size, len(W), int(live[:c.d].sum()), seconds]


def other(a, seed):
    """
    cnn: three convolutions with stride 2 and one linear layer, like batches/mnist1d_cnn.py
    window: the network with the same sharing as our circuit, two layers on every window, votes added up
    forest: 500 trees on all bits of the curve
    """
    x, y, xt, yt = curves(a.examples, a.data)
    if a.encoding == 'real':
        groups = [[z[None]] for z in (x, xt)]
    elif a.encoding.startswith('kept:'):  # the units that a circuit chose, with --keep
        import pickle
        with open(f'{a.encoding[5:]}.{seed}', 'rb') as f:
            units = pickle.load(f)
        groups = [[(slide(z, w) > t)[None].astype(np.uint8) for w, t in units] for z in (x, xt)]
    else:
        groups = encode(a.encoding, x, (x, xt))
    # channels of filters that do not fit at the end are 0 there
    F, Ft = (np.concatenate([np.pad(g.astype(np.float32), ((0, 0), (0, 0), (0, LENGTH - g.shape[2]))) for g in gs]).transpose(1, 0, 2) for gs in groups)
    start = time.perf_counter()
    if a.mode == 'forest':
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(500, random_state=seed, max_features=a.features if a.features else 'sqrt').fit(F.reshape(len(F), -1), y)
        bad = [100 * float((m.predict(f.reshape(len(f), -1)) != z).mean()) for f, z in ((F, y), (Ft, yt))]
        return [*bad, 0, F.shape[1], F.shape[1], time.perf_counter() - start]
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    w, nn = a.width, torch.nn
    if a.mode == 'cnn':
        block = lambda i: [nn.Conv1d(i, w, 5, 2, 2), nn.ReLU()]
        m = nn.Sequential(*block(F.shape[1]), *block(w), *block(w), nn.Flatten(), nn.Linear(w * 5, 10))
    else:
        class Window(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(nn.Conv1d(F.shape[1], w, a.window, a.stride), nn.ReLU(), nn.Conv1d(w, w, 1), nn.ReLU(), nn.Conv1d(w, 10, 1))

            def forward(self, z):
                z = self.net(z)
                return z.sum(2) / z.shape[2] ** .5  # as the votes of the circuit are scaled
        m = Window()
    F, Ft, y, yt = torch.tensor(F), torch.tensor(Ft), torch.tensor(y), torch.tensor(yt)
    o = torch.optim.AdamW(m.parameters(), a.rate, weight_decay=a.decay)
    for e in range(a.epochs):
        for g in o.param_groups:
            g['lr'] = a.rate * (1 - e / a.epochs)
        for i in torch.randperm(len(F)).split(100):
            o.zero_grad()
            nn.functional.cross_entropy(m(F[i]), y[i]).backward()
            o.step()
    with torch.no_grad():
        bad = [100 * float((m(f).argmax(1) != z).float().mean()) for f, z in ((F, y), (Ft, yt))]
    return [*bad, sum(p.numel() for p in m.parameters()), F.shape[1], F.shape[1], time.perf_counter() - start]


def check():
    x, y, xt, yt = curves(600, 7)
    X, Y, Xt, Yt = mnist1d(600, 8, 7)
    groups = encode('levels:8', x, (x, xt))
    for g, old, z in zip(groups, (X, Xt), (x, xt)):
        new, P = window_bits(g, 16, 2)
        assert (new == windows(old, 8, 16, 2)[0]).all() and P == 13
    print('levels:8 are the old bits, in the old order')
    # thresholds do not depend on the test curves: other test curves, same training bits, and each test curve alone
    spec = 'levels:4+gray:3+binary:3+compare:2:1,3+mean:2:3+slope:2:2+bend:2:2+random:8:5:3'
    a, b = encode(spec, x, (x, xt)), encode(spec, x, (x, xt[:1]))
    assert all((p == q).all() for p, q in zip(a[0], b[0])) and all((p[:, :1] == q).all() for p, q in zip(a[1], b[1]))
    W, P = window_bits(a[1], 16, 2)
    assert (W[len(W) - 1].reshape(-1, P)[:, 3] == a[1][-1][7, :, 11 + 6]).all()  # last unit, offset 11, position 3
    # one free unit against plain loops, and its best threshold against all tables tried directly
    rng = np.random.default_rng(0)
    free = Free(x, 6, 0, 16, 2, 13, '1:7:3', .5, rng)
    for u in free.unit:
        direct = np.array([sum(w * curve[i + 2 * p] for i, w in zip(u[0], u[1])) > u[2] for curve in x[:50] for p in range(13)])
        assert (free.bits(u)[:650] != direct).mean() < .002  # rounding
    q, o = rng.normal(size=600 * 13).astype(np.float32), rng.integers(0, 2, 600 * 13).astype(np.uint8)
    q += np.where(slide(x, [1.])[:, :26:2].ravel() > .3, .3, 0).astype(np.float32)
    for near in ([], free.unit):
        for _ in range(20):
            _, gain, unit, table = free.best(o, q, rng, 0., near)
            out = table >> (free.bits(unit) + 2 * o.astype(int)) & 1
            assert abs((out * q).sum() - gain) < 3, (gain, (out * q).sum())  # a case on the edge of a bin may differ
    print('free units: bits and gains are right')
    # the signals kept during learning equal a separate evaluation of the circuit with the units, also on new curves
    W = np.stack([free.bits(u) for u in free.unit])
    c = Circuit(6, 10, 30, 3, rng)
    learn(c, W, y, 13, rng, 150, 3, 20, .5, free)
    seen = []
    learn(c, np.stack([free.bits(u) for u in free.unit]), y, 13, rng, 30, 3, 20, .5, free, watch=lambda s, V: seen.append(all((V[i] == free.bits(u)).all() for i, u in enumerate(free.unit))))
    assert all(seen)
    print('learning: the slots always hold the bits of their units')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'circuit', 'cnn', 'window', 'forest'])
    p.add_argument('--encoding', default='levels:8')
    p.add_argument('--data', type=int, default=7, help='7 for tuning, 51 for the final test')
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--window', type=int, default=16)
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--gates', type=int, default=512)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--pick', type=int, default=4)
    p.add_argument('--wires', type=int, default=128)
    p.add_argument('--inputs', type=float, default=-1., help='share of candidate wires from the inputs; negative: uniform')
    p.add_argument('--sharp0', type=float, default=.03, help='how sharply votes count at the start')
    p.add_argument('--sharp', type=float, default=1., help='and from 80%% of the steps on. Equal to --sharp0: no schedule')
    p.add_argument('--single', action='store_true', help='if the changes of a step fail together, try them one after the other')
    p.add_argument('--free', default='', help='draws per gate : width : most numbers per unit')
    p.add_argument('--change', type=float, default=0., help='share of fresh units that are small changes of units in use')
    p.add_argument('--slots', type=int, default=1024, help='places for free units')
    p.add_argument('--keep', default='', help='file for the free units in use; --encoding kept:FILE reads them')
    p.add_argument('--old', action='store_true', help='use shared_scaling.learn itself')
    p.add_argument('--width', type=int, default=64, help='of the networks')
    p.add_argument('--decay', type=float, default=1.)
    p.add_argument('--rate', type=float, default=3e-3)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--features', type=float, default=0., help='share of features per split of the forest, 0: square root')
    p.add_argument('--seeds', type=int, nargs='*', default=[1])
    a = p.parse_args()
    if a.mode == 'check':
        check()
    else:
        r = np.array([(circuit if a.mode == 'circuit' else other)(a, s) for s in a.seeds])
        print(f'train {r[:, 0].mean():.1f}% test {r[:, 1].mean():.1f}% (each {" ".join(f"{v:.1f}" for v in r[:, 1])}) | size {r[:, 2].mean():.0f} | inputs {r[0, 3]:.0f}, used {r[:, 4].mean():.0f} | {r[:, 5].mean():.0f} s')
