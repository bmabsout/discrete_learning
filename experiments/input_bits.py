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
As in shared_scaling.py a step is kept if the loss rises by no more than the heat, which falls to 0.

Discrete inputs (--round 6): the numbers become integers of 6 bits, 0 to 63 between the 0.1 and 99.9 % points of the
training curves. Then two more fixed parts have integer thresholds, and --grid 2 makes free units discrete:
  whole:4          x_i >= t for t = 4, 8, 12 ...
  pairs:2:1,2,3    x_(i+lag) - x_i >= t for multiples t of 2 that are neither rarely nor nearly always reached
With --grid all free units are x_i >= t or x_i - x_j >= t with t a multiple of the grid, so that everything is
integer arithmetic. Net builds such comparisons from two-input gates and counts them.

--held 2000 keeps that many further examples out of the training set and measures on them instead of the test curves.
--pool 16000 --rest measures on the 12000 drawn but unused curves and the 2000 test curves; what is learned stays the same.
With --held 2000 as well: on the 12000 and the 2000 held ones, not on the test curves.
--batch, --price: learn on a changing part of the examples; charge for gates and free units in use.

A network as teacher. `window --exact` reads exactly the input bits of the circuit's window (without it the filters of
the bank reach further: windows of 5 with differences up to 4 places see 9 numbers) and --save keeps its weights.
circuit --teacher FILES learns the mean of these networks: --soft is their share in the class probabilities of a curve,
--local the weight of a second loss that compares the votes with the teacher's at every single position. --extra adds
curves made from the training part, with the classes of their origin or, by --soft, the teacher's probabilities.

  python input_bits.py check
  python input_bits.py circuit --encoding levels:8 --gates 512 --pick 4 --steps 3000 --data 7
  python input_bits.py circuit --encoding levels:8 --free 32:7:3 --gates 512 --pick 4 --steps 3000 --data 7
  python input_bits.py circuit --round 6 --encoding whole:4 --free 32:7:2 --grid 2 --change .5 --inputs .5 --held 2000
  python input_bits.py cnn --encoding real --data 7          (needs torch; also: window, forest)
"""
import argparse
import hashlib
import os
import pickle
import sys
import tempfile
import time

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange

import scaling
from discover_sharing import TABLES, quadrants, swap
from scaling import Circuit, follow, forward, kind, liveness, mnist1d, readers
from shared_scaling import counts, effects, pool, softmax, windows

LENGTH = 40
REAL = np.array([kind(t) == 3 for t in range(16)], np.float32)  # tables that need both inputs


def curves(examples, seed, pool=0, tests=2000):
    """The numbers behind scaling.mnist1d: training curves, classes, test curves, classes"""
    x, y, xt, yt = scaling.curves(examples, seed, pool, tests)
    return x.astype(np.float32), y, xt.astype(np.float32), yt


def load(a, world=lambda z: z):
    """Training curves, classes, and the curves and classes to measure on: the test curves, or with --held others from the training part. world: a change of all curves"""
    x, y, xt, yt = curves(max(a.examples, a.pool) + a.held, a.data)
    if getattr(a, "rest", False):  # the held ones are the last of x
        xt, yt = (x[a.examples:], y[a.examples:]) if a.held else (np.concatenate([x[a.examples:], xt]), np.concatenate([y[a.examples:], yt]))
    elif a.held:
        xt, yt = x[-a.held:], y[-a.held:]
    x, y, xt = world(x[:a.examples]), y[:a.examples], world(xt)
    if a.round:
        lo, hi = np.quantile(x, [.001, .999])
        x, xt = (np.clip(np.floor((z - lo) / (hi - lo) * 2 ** a.round), 0, 2 ** a.round - 1).astype(np.float32) for z in (x, xt))
    return x, y, xt, yt


def more_curves(x, y, a, seed):
    """a.extra curves made from the training curves x, and their class shares (10, examples) from the origin"""
    rng, n = np.random.default_rng([seed, 5]), a.extra
    i, one = rng.integers(len(x), size=n), np.eye(10, dtype=np.float32)
    if a.kind == 'mix':  # of two curves, the first counts more
        k, part = rng.integers(len(x), size=n), rng.uniform(.5, 1, (n, 1)).astype(np.float32)
        z, share = part * x[i] + (1 - part) * x[k], part * one[y[i]] + (1 - part) * one[y[k]]
    else:  # moved by up to 2 places, stretched by about 10 %, smooth noise of 1.5 steps
        z = np.take_along_axis(x[i], np.clip(np.arange(LENGTH) + rng.integers(-2, 3, (n, 1)), 0, LENGTH - 1), 1)
        middle = z.mean(1, keepdims=True)
        noise = rng.normal(size=(n, LENGTH + 4)) @ np.array([[max(0, 3 - abs(r - c - 2)) for c in range(LENGTH)] for r in range(LENGTH + 4)]) / 19 ** .5
        z, share = middle + (z - middle) * np.exp(rng.normal(size=(n, 1)) * .1) + 1.5 * noise, one[y[i]]
    return np.clip(np.round(z), 0, 2 ** a.round - 1).astype(np.float32), share.T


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
        elif name in ('whole', 'pairs'):
            top = 2 ** int(np.ceil(np.log2(x.max() + 1)))
            for lag in [0] if name == 'whole' else [int(s) for s in args[1].split(',')]:
                w = [1.] if lag == 0 else [-1.] + [0.] * (lag - 1) + [1.]
                v = slide(x, w)
                levels = [t for t in range(-top + n, top, n) if .02 < (v >= t).mean() < .98]
                for o, z in zip(out, others):
                    o.append(np.stack([slide(z, w) > t - .5 for t in levels]).astype(np.uint8))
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
        if width > window:  # wider than the window: fits nowhere
            continue
        at = np.arange(window - width + 1)[:, None] + stride * np.arange(P)  # (offset, position)
        rows.append(g[:, :, at].transpose(0, 2, 1, 3).reshape(len(g) * len(at), -1))
    return np.ascontiguousarray(np.concatenate(rows)), P


@njit(parallel=True, cache=True, fastmath=True)
def soft_loss(Z, target, scale, prob):
    """shared_scaling.softmax with a share of every class (classes, examples) instead of one class"""
    loss = 0.
    for e in prange(Z.shape[1]):
        top, total, gold = Z[0, e], 0., 0.
        for j in range(1, len(Z)):
            top = max(top, Z[j, e])
        for j in range(len(Z)):
            prob[j, e] = np.exp(np.float32(Z[j, e] - top) * scale)
            total += prob[j, e]
            gold += target[j, e] * (Z[j, e] - top) * scale
        for j in range(len(Z)):
            prob[j, e] /= total
        loss += np.log(total) - gold
    return loss


@njit(parallel=True, cache=True, fastmath=True)
def soft_effects(d, at, A, B, T, V, live, todo, votes, P, prob, target, scale, pooled, near, aim, local, keen, D, moved, queue, shift, q):
    """
    shared_scaling.effects for the loss pooled * (curve) + local * (every position by itself). prob, target: probabilities
    and shares per curve; near, aim: the same per case, where a vote counts keen * scale
    """
    start, who = readers(d, A, B, T, live, len(V))
    J, C, m = len(prob), V.shape[1], 2 * votes
    G = np.exp(np.arange(-m, m + 1).astype(np.float32) * scale) - 1
    N = np.exp(np.arange(-m, m + 1).astype(np.float32) * scale * keen) - 1
    for g in prange(d, len(V)):
        if not todo[g]:
            continue
        i, touched = get_thread_id(), np.zeros(J, np.bool_)
        follow(d, at, A, B, T, V, start, who, g, votes, D[i], moved[i], queue[i], shift[i], touched)
        r, v, u, gold = q[g - d], V[g], np.zeros(C, np.float32), np.zeros(C, np.float32)
        r[:] = 0
        for j in range(J):
            if touched[j]:
                for c in range(C):
                    z = shift[i, j, c]
                    if z:
                        e = c // P
                        r[c] += prob[j, e] * G[z + m]
                        gold[c] += pooled * scale * target[j, e] * z
                        if local > 0:
                            u[c] += near[j, c] * N[z + m]
                            gold[c] += local * keen * scale * aim[j, c] * z
        for c in range(C):
            r[c] = pooled * np.log1p(r[c]) + local * np.log1p(u[c]) - gold[c]
            if not v[c]:
                r[c] = -r[c]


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


@njit(cache=True, fastmath=True)
def whole_bins(v, top, grid, b):
    for c in range(len(v)):
        b[c] = (np.int64(v[c]) + top) // grid


class Free:
    """Threshold units in the slots of the inputs: place, weights and threshold of each"""

    def __init__(self, x, slots, first, window, stride, P, spec, change, rng, grid=0, top=0):
        self.grid, self.top = grid, top  # grid > 0: whole numbers below top, weights 1 and -1, thresholds multiples of grid
        self.x, self.window, self.stride, self.P, self.first, self.change = x, window, stride, P, first, change
        self.draws, self.width, self.count = (int(s) for s in spec.split(':'))
        self.unit = [None] * slots  # slots before `first` hold fixed bits
        self.v, self.b, self.h = np.empty(len(x) * P, np.float32), np.empty(len(x) * P, np.int64), np.empty(2 * self.bins(), np.float32)
        for s in range(first, slots):
            places, w = self.draw(rng)
            unit_values(x, places, w, stride, P, self.v)
            t = rng.choice(self.v)
            self.unit[s] = places, w, np.float32(np.round(t / grid) * grid - .5 if grid else t)

    def bins(self):
        return 2 * self.top // self.grid if self.grid else 64

    def draw(self, rng, near=None):
        if near is not None:  # a small change of a unit in use
            places, w, _ = near
            places, w = places.copy(), w if self.grid else w + rng.normal(size=len(w)).astype(np.float32) * np.float32(10 ** rng.uniform(-2, -.3))
            if self.grid or rng.random() < .3:  # one number is replaced by another close to it
                i, new = rng.integers(len(w)), places[rng.integers(len(w))] + rng.integers(-2, 3)
                if 0 <= new < self.window and new not in places:
                    places[i] = new
        else:
            k = rng.integers(1, self.count + 1)  # also single numbers and pairs
            places = rng.integers(0, self.window - self.width + 1) + rng.choice(self.width, k, replace=False)
            w = rng.normal(size=k).astype(np.float32)
            if k == 2 and rng.random() < .5:
                w[:] = 1, -1  # an exact comparison
        if self.grid:
            return places, np.array([1, -1][:len(places)], np.float32)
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
            n = self.bins()
            if self.grid:
                lo, hi = -self.top, self.top
                whole_bins(self.v, self.top, self.grid, self.b)
            else:
                to_bins(self.v, lo, hi, n, self.b)
            histogram(self.b, o, q, n, self.h)
            below = np.cumsum(self.h.reshape(n, 2), 0)[:-1]  # unit is 0 up to this bin
            above = self.h.reshape(n, 2).sum(0) - below
            Q = np.stack([below[:, 0], above[:, 0], below[:, 1], above[:, 1]], 1)  # quadrant unit + 2 o
            value = np.maximum(Q, 0).sum(1)
            j = value.argmax()
            noisy = value[j] + h * rng.gumbel()
            if noisy > top[0]:
                top = noisy, value[j], (places, w, np.float32(lo + (hi - lo) * (j + 1) / n - (.5 if self.grid else 0))), int((Q[j] > 0) @ [1, 2, 4, 8])
        return top


class State:
    """
    Keeps an unfinished run in a file, so that the same command continues it. With the environment variable
    KEEP_STATE=FOLDER every run of `circuit` does this. The continued run gives exactly the result of an uninterrupted one
    """

    def __init__(self, path, every=240.):
        self.path, self.every, self.start, self.before = path, every, time.perf_counter(), 0.
        self.last = self.start

    def seconds(self):
        return self.before + time.perf_counter() - self.start

    def save(self, step, c, free, rng):
        if time.perf_counter() - self.last < self.every:
            return
        with open(self.path + '.new', 'wb') as f:
            pickle.dump((step, c.A, c.B, c.T, free.unit if free else None, rng.bit_generator.state, self.seconds()), f)
        os.replace(self.path + '.new', self.path)
        self.last = time.perf_counter()

    def load(self, c, free, rng):
        if not os.path.exists(self.path):
            return 0
        with open(self.path, 'rb') as f:
            step, c.A[:], c.B[:], c.T[:], unit, rng.bit_generator.state, self.before = pickle.load(f)
        if free:
            free.unit[:] = unit
        print('continues at step', step, file=sys.stderr, flush=True)
        return step

    def done(self):
        if os.path.exists(self.path):
            os.remove(self.path)


def learn(c, X, y, P, rng, steps, pick, wires=128, inputs=-1., free=None, heat=.3, sharp0=.03, sharp=1., single=False, watch=None, batch=0, price=0., state=None, aim=None, pooled=1., local=0., keen=1.):
    """
    The descent of shared_scaling.learn with `pick` gates per step, but with a choice of how candidate wires are
    drawn: inputs < 0 uniformly from all signals of earlier layers, otherwise this share from the inputs and the
    rest from gates. free: draw fresh threshold units too, afterwards free.unit has the units of the slots.
    batch: learn on so many examples, others every 10 steps. price: nats per gate and per free unit in use, counted
    at the final sharpness of the votes and in proportion before. state: a State, to continue after an interruption. y may also be shares (classes, examples); then aim are
    shares (classes, cases) for the votes of single positions, and the loss is pooled * (curves) + local * (positions)
    """
    first = state.load(c, free, rng) if state else 0
    if first and free:
        for s in range(free.first, c.d):
            X[s] = free.bits(free.unit[s])
    everything, classes, curve, soft, aims = X, y, free.x if free else None, y.ndim == 2, aim
    if batch:
        everything = X.copy()
        X, y, aim = X[:, :batch * P], y[..., :batch], aim[:, :batch * P] if local else None
    d, at, K, J, votes, C = c.d, c.at, c.K, c.J, c.votes, X.shape[1]
    V, S, live = np.zeros((at[-1], C), np.uint8), np.zeros((J, C), np.int16), np.zeros(at[-1], bool)
    V[:d] = X
    Z, prob, q = np.zeros((J, C // P), np.int64), np.zeros((J, C // P), np.float32), np.zeros((K, C), np.float32)
    n = get_num_threads()
    D, moved, queue, shift = np.zeros((n, at[-1], C), np.uint8), np.zeros((n, at[-1]), np.uint8), np.zeros((n, at[-1]), np.int64), np.zeros((n, J, C), np.int16)
    near_prob = np.zeros((J, C) if local else (J, 1), np.float32)

    def loss():
        if not soft:
            return softmax(Z, y, scale, prob)
        return pooled * soft_loss(Z, y, scale, prob) + (local * soft_loss(S, aim, np.float32(keen * scale), near_prob) if local else 0.)

    def draw(n, below):
        if inputs < 0 or below == d:
            return rng.integers(0, below, n)
        return np.where(rng.random(n) < inputs, rng.integers(0, d, n), rng.integers(d, below, n))
    for step in range(first, steps):
        if state and step % 10 == 0:
            state.save(step, c, free, rng)
        f = step / steps
        scale = np.float32(sharp0 * (sharp / sharp0) ** min(1., f / .8) / (votes * P) ** .5)
        h = heat * 2 * scale * max(0., 1 - f / .8)
        cost = price * float(scale) * (votes * P) ** .5 / sharp
        if batch and step % 10 == 0:
            now = np.sort(rng.choice(classes.shape[-1], batch, replace=False))
            cases = (now[:, None] * P + np.arange(P)).ravel()
            np.take(everything, cases, 1, V[:d])
            y, aim = classes[..., now], aims[:, cases] if local else None
            if free:
                free.x, free.v, free.b = curve[now], np.empty(C, np.float32), np.empty(C, np.int64)
        size = liveness(d, at, c.A, c.B, c.T, live) + (live[free.first:d].sum() if free else 0)
        dead = np.flatnonzero(~live[d:])
        c.A[dead], c.B[dead], c.T[dead] = [draw(1, b)[0] for b in c.below[dead]], [draw(1, b)[0] for b in c.below[dead]], rng.integers(1, 15, len(dead))
        forward(d, at, c.A, c.B, c.T, V, votes, S)
        pool(S, P, Z)
        before = loss() + cost * size
        gates = rng.choice(np.flatnonzero(live[d:]), min(pick, int(live[d:].sum())), replace=False)
        todo = np.zeros_like(live)
        todo[d + gates] = True
        if soft:
            soft_effects(d, at, c.A, c.B, c.T, V, live, todo, votes, P, prob, y, scale, np.float32(pooled), near_prob, aim if local else near_prob, np.float32(local), np.float32(keen), D, moved, queue, shift, q)
        else:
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
            value, tables = np.maximum(Q, 0).sum(1), None
            if price:  # tables that need one input or none are no gate
                tables = Q @ TABLES - cost * REAL
                value, was = tables.max(1), was - cost * REAL[t]
            noisy = value + h * rng.gumbel(size=len(cand))
            s = noisy.argmax()
            gain, wire, table = value[s], cand[s], int((Q[s] > 0) @ [1, 2, 4, 8]) if tables is None else int(tables[s].argmax())
            top = noisy[s]
            if free and slots:
                new = free.best(V[other], q[g], rng, h, near)
                if new[0] - 2 * cost > top:  # one more unit, and a gate
                    top, gain, table = new[0] - 2 * cost, new[1], new[3]
                    wire = slots.pop()
                    free.unit[wire] = new[2]
                    V[wire] = free.bits(new[2])
                    if batch:
                        everything[wire] = free.bits(new[2], curve)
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
            size = liveness(d, at, c.A, c.B, c.T, live) + (live[free.first:d].sum() if free else 0) if price else 0
            return loss() + cost * size, old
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
    if free:
        free.x, free.v, free.b = curve, np.empty(len(curve) * P, np.float32), np.empty(len(curve) * P, np.int64)
    return liveness(d, at, c.A, c.B, c.T, live)


class Net:
    """Two-input gates for comparisons of whole numbers. A signal is 0, 1 or +-(number of the wire + 2); equal gates are built once"""

    def __init__(self):
        self.made, self.gates = {}, []  # wires: inputs are ('x', place, bit), gates ('and' or 'xor', a, b)

    def wire(self, what):
        if what not in self.made:
            self.made[what] = len(self.gates) + 2
            self.gates.append(what)
        return self.made[what]

    def no(self, a):
        return 1 - a if a in (0, 1) else -a

    def both(self, a, b):
        if a == 0 or b == 0 or a == self.no(b):
            return 0
        if a == 1 or a == b:
            return b
        return a if b == 1 else self.wire(('and', min(a, b), max(a, b)))

    def differ(self, a, b):
        if a in (0, 1) or b in (0, 1):
            a, b = (b, a) if a in (0, 1) else (a, b)
            return a ^ b if a in (0, 1) else self.no(a) if b else a
        if abs(a) == abs(b):
            return int(a != b)
        w = self.wire(('xor', min(abs(a), abs(b)), max(abs(a), abs(b))))
        return w if (a < 0) == (b < 0) else -w

    def carry(self, a, b, c):  # majority; a constant input makes it an and or an or
        if a in (0, 1):
            a, b, c = c, a, b
        if b in (0, 1):
            b, c = c, b
        if c == 0:
            return self.both(a, b)
        if c == 1:
            return self.no(self.both(self.no(a), self.no(b)))
        return self.differ(b, self.both(self.differ(a, b), self.differ(b, c)))

    def add(self, number, t, n):
        """number + t >= 0 as n bits"""
        out, c = [], 0
        for k in range(n):
            a, b = number[k] if k < len(number) else 0, t >> k & 1
            out.append(self.differ(self.differ(a, c), b))
            c = self.carry(a, c, b)
        return out

    def unit(self, places, weights, t, bits):
        """x_i >= t, or x_i - x_j >= t if there are two places"""
        x = [[self.wire(('x', int(p), k)) for k in range(bits)] for p in places]
        if len(places) == 1:
            if t <= 0 or t >= 2 ** bits:
                return int(t <= 0)
            a, b = x[0], [t >> k & 1 for k in range(bits)]
        else:
            a, b = self.add(x[0], max(0, -t), bits + 1), self.add(x[1], max(0, t), bits + 1)
        c = 1  # a >= b: no borrow
        for u, v in zip(a, b):
            c = self.carry(u, self.no(v), c)
        return c

    def size(self, outputs):
        seen, stack = set(), [abs(o) for o in outputs if o not in (0, 1)]
        while stack:
            w = stack.pop()
            if w not in seen and self.gates[w - 2][0] != 'x':
                seen.add(w)
                stack += [abs(s) for s in self.gates[w - 2][1:]]
        return len(seen)

    def values(self, x):
        """Values of all wires for whole numbers x (cases, places)"""
        out = [None, None]
        get = lambda s: out[s] if s > 0 else 1 - out[-s]
        for what in self.gates:
            out.append(x[:, what[1]] >> what[2] & 1 if what[0] == 'x' else get(what[1]) & get(what[2]) if what[0] == 'and' else get(what[1]) ^ get(what[2]))
        return out


def gates_of(units, bits):
    """Two-input gates for all these discrete units in one window, equal parts built once"""
    n = Net()
    return n.size([n.unit(p, w, int(np.ceil(t)), bits) for p, w, t in units])


def bank_units(encoding, x, window):
    """The units of whole and pairs in the order of window_bits"""
    out, top = [], 2 ** int(np.ceil(np.log2(x.max() + 1)))
    for part in encoding.split('+'):
        name, n, *lags = part.split(':')
        for lag in [0] if name == 'whole' else [int(s) for s in lags[0].split(',')]:
            v = slide(x, [1.] if lag == 0 else [-1.] + [0.] * (lag - 1) + [1.])
            for t in range(-top + int(n), top, int(n)):
                if .02 < (v >= t).mean() < .98:
                    out += [([i + lag, i][:1 + (lag > 0)], None, t) for i in range(window - lag)]
    return out


def teach(files, W, a):
    """Mean votes (classes, cases) of the networks in these files for the input bits W, in the units of the sum over a curve"""
    out = 0.
    for name in files.split(','):
        m = np.load(name)
        assert (str(m['encoding']), int(m['window']), int(m['stride'])) == (a.encoding, a.window, a.stride), 'another window'
        for k in range(0, W.shape[1], 4096):
            z = W[:, k:k + 4096].T.astype(np.float32)
            for i in range(3):
                z = z @ m[f'w{i}'].T + m[f'b{i}']
                z = np.maximum(z, 0) if i < 2 else z
            if k == 0:
                votes = np.zeros((z.shape[1], W.shape[1]), np.float32)
            votes[:, k:k + 4096] = z.T
        out = out + votes / len(files.split(','))
    return out / len(range(0, LENGTH + 1 - a.window, a.stride)) ** .5


def shares(z):
    """Softmax over the classes"""
    z = np.exp(z - z.max(0))
    return (z / z.sum(0)).astype(np.float32)


def circuit(a, seed):
    """One run: train error, test error, gates in use, input bits, input bits in use, seconds. With --keep the units in use are saved for the other learners"""
    x, y, xt, yt = load(a)
    rng, start = np.random.default_rng(seed), time.perf_counter()
    P = len(range(0, LENGTH + 1 - a.window, a.stride))
    groups = encode(a.encoding, x, (x, xt)) if a.encoding != 'none' else ([], [])
    W, Wt = (window_bits(g, a.window, a.stride)[0] if g else np.zeros((0, len(z) * P), np.uint8) for g, z in zip(groups, (x, xt)))
    free, first, goal, aim, own = None, len(W), y, None, W.shape[1]  # own: cases of the real curves
    assert not (a.free and (a.teacher or a.extra))
    if a.teacher or a.extra:
        goal = np.eye(10, dtype=np.float32)[y].T
        if a.extra:
            z, share = more_curves(x, y, a, seed)
            W = np.concatenate([W, window_bits(encode(a.encoding, x, (z,))[0], a.window, a.stride)[0]], 1)
            goal = np.concatenate([goal, share], 1)
        if a.teacher:
            votes = teach(a.teacher, W, a) / a.temper
            goal = (1 - a.soft) * goal + a.soft * shares(votes.reshape(10, -1, P).sum(2))
            aim = shares(a.keen * votes)
    if a.free:
        free = Free(x, first + a.slots, first, a.window, a.stride, P, a.free, a.change, rng, a.grid, 2 ** a.round if a.grid else 0)
        W = np.concatenate([W, np.stack([free.bits(u) for u in free.unit[first:]])])
    c = Circuit(len(W), 10, a.gates // a.depth, a.depth, rng)
    state = None
    if os.environ.get('KEEP_STATE') and not a.old:
        name = hashlib.sha256(repr((sorted((k, v) for k, v in vars(a).items() if k != 'seeds'), seed)).encode()).hexdigest()[:16]
        os.makedirs(os.environ['KEEP_STATE'], exist_ok=True)
        state = State(os.path.join(os.environ['KEEP_STATE'], name))
    if a.old:
        from shared_scaling import learn as learn_old
        size = learn_old(c, W, y, P, rng, a.steps, a.wires, pick=a.pick)
    else:
        size = learn(c, W, goal, P, rng, a.steps, a.pick, a.wires, a.inputs, free, sharp0=a.sharp0, sharp=a.sharp, single=a.single, batch=a.batch, price=a.price, state=state, aim=aim, pooled=a.pooled, local=a.local, keen=a.keen)
    seconds = state.seconds() if state else time.perf_counter() - start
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
    extra = np.nan  # two-input gates for the inputs in use, if they are discrete
    if a.round and (a.grid or not a.free) and all(z.split(':')[0] in ('whole', 'pairs') for z in a.encoding.split('+') if z != 'none'):
        units = (bank_units(a.encoding, x, a.window) if a.encoding != 'none' else []) + (free.unit[first:] if free else [])
        assert len(units) == len(W)
        extra = gates_of([u for u, on in zip(units, live) if on], a.round)
    if state:
        state.done()
    if a.votes:
        np.save(f'{a.votes}.{seed}', np.concatenate([counts(c, Wt, P), yt[None]]))
    if a.teacher:  # how well it is imitated: other class than the teacher, and correlation of the votes of single positions
        for name, w in (('train', W[:, :own]), ('extra', W[:, own:]), ('measured', Wt)):
            if w.shape[1]:
                mine, its = counts(c, w, 1), teach(a.teacher, w, a)
                other_class = 100 * (mine.reshape(10, -1, P).sum(2).argmax(0) != its.reshape(10, -1, P).sum(2).argmax(0)).mean()
                r = np.corrcoef((mine - mine.mean(0)).ravel(), (its - its.mean(0)).ravel())[0, 1]
                print(f'seed {seed} {name}: not the class of the teacher {other_class:.1f}%, votes per position r = {r:.3f}')
    bad = [100 * float((counts(c, w, P).argmax(0) != z).mean()) for w, z in ((W[:, :own], y), (Wt, yt))]
    return [*bad, size, len(W), int(live[:c.d].sum()), seconds, extra]


def other(a, seed):
    """
    cnn: three convolutions with stride 2 and one linear layer, like batches/mnist1d_cnn.py
    window: the network with the same sharing as our circuit, two layers on every window, votes added up
    forest: 500 trees on all bits of the curve
    """
    x, y, xt, yt = load(a)
    if a.encoding == 'real':
        groups = [[z[None] / (2 ** a.round / 4 if a.round else 1)] for z in (x, xt)]
    elif a.encoding.startswith('kept:'):  # the units that a circuit chose, with --keep
        import pickle
        with open(f'{a.encoding[5:]}.{seed}', 'rb') as f:
            units = pickle.load(f)
        groups = [[(slide(z, w) > t)[None].astype(np.uint8) for w, t in units] for z in (x, xt)]
    else:
        groups = encode(a.encoding, x, (x, xt))
    # channels of filters that do not fit at the end are 0 there
    F, Ft = (np.concatenate([np.pad(g.astype(np.float32), ((0, 0), (0, 0), (0, LENGTH - g.shape[2]))) for g in gs]).transpose(1, 0, 2) for gs in groups)
    if a.exact:  # the bits of the circuit's window, positions as places
        F, Ft = (window_bits(g, a.window, a.stride) for g in groups)
        F, Ft = (w.reshape(len(w), -1, P).transpose(1, 0, 2).astype(np.float32) for w, P in (F, Ft))
    start, real = time.perf_counter(), len(F)
    if a.mode == 'forest':
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(500, random_state=seed, max_features=a.features if a.features else 'sqrt').fit(F.reshape(len(F), -1), y)
        bad = [100 * float((m.predict(f.reshape(len(f), -1)) != z).mean()) for f, z in ((F, y), (Ft, yt))]
        return [*bad, 0, F.shape[1], F.shape[1], time.perf_counter() - start, np.nan]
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
                self.net = nn.Sequential(nn.Conv1d(F.shape[1], w, *((1, 1) if a.exact else (a.window, a.stride))), nn.ReLU(), nn.Conv1d(w, w, 1), nn.ReLU(), nn.Conv1d(w, 10, 1))

            def forward(self, z):
                z = self.net(z)
                return z.sum(2) / z.shape[2] ** .5  # as the votes of the circuit are scaled
        m = Window()
    F, Ft, y, yt = torch.tensor(F), torch.tensor(Ft), torch.tensor(y), torch.tensor(yt)
    goal = y
    if a.extra:
        assert a.exact
        z, share = more_curves(x, y.numpy(), a, seed)
        w, P = window_bits(encode(a.encoding, x, (z,))[0], a.window, a.stride)
        F = torch.cat([F, torch.tensor(w.reshape(len(w), -1, P).transpose(1, 0, 2).astype(np.float32))])
        goal = torch.cat([nn.functional.one_hot(y, 10).float(), torch.tensor(share.T)])
    o = torch.optim.AdamW(m.parameters(), a.rate, weight_decay=a.decay)
    for e in range(a.epochs):
        for g in o.param_groups:
            g['lr'] = a.rate * (1 - e / a.epochs)
        for i in torch.randperm(len(F)).split(100):
            o.zero_grad()
            nn.functional.cross_entropy(m(F[i]), goal[i]).backward()
            o.step()
    F = F[:real]
    if a.save:
        layers = [t for t in m.net if isinstance(t, nn.Conv1d)]
        parts = {f'{n}{i}': t.detach().numpy().reshape(len(t), -1).squeeze() for i, l in enumerate(layers) for n, t in (('w', l.weight), ('b', l.bias))}
        np.savez(f'{a.save}.{seed}.npz', encoding=a.encoding, window=a.window, stride=a.stride, **parts)
    with torch.no_grad():
        run = lambda f: torch.cat([m(part) for part in f.split(2000)])
        bad = [100 * float((run(f).argmax(1) != z).float().mean()) for f, z in ((F, y), (Ft, yt))]
        if a.votes:  # to add up networks as well: the logarithms of their probabilities
            np.save(f'{a.votes}.{seed}', np.concatenate([torch.log_softmax(run(Ft), 1).numpy().T, yt[None].numpy()]))
    return [*bad, sum(p.numel() for p in m.parameters()), F.shape[1], F.shape[1], time.perf_counter() - start, np.nan]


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
    # discrete units: learned on whole numbers, integer thresholds on the grid, and their gates against the comparison itself
    whole = np.clip(np.floor(x * 12 + 32), 0, 63).astype(np.float32)
    free2 = Free(whole, 6, 0, 16, 2, 13, '1:7:2', .5, rng, 2, 64)
    for near in ([], free2.unit):
        for _ in range(20):
            _, gain, unit, table = free2.best(o, q, rng, 0., near)
            out = table >> (free2.bits(unit) + 2 * o.astype(int)) & 1
            assert abs((out * q).sum() - gain) < .05 and (unit[2] + .5) % 2 == 0 and set(np.abs(unit[1])) == {1}
    a, b = (g.ravel() for g in np.meshgrid(np.arange(64), np.arange(64)))
    pair, tried = np.stack([a, b], 1), 0
    for t in range(-64, 65):
        for places in ([0], [0, 1]):
            n = Net()
            u = n.unit(places, None, t, 6)
            v = np.full(4096, u) if u in (0, 1) else n.values(pair)[u] if u > 0 else 1 - n.values(pair)[-u]
            assert (v == ((a if len(places) == 1 else a - b) >= t)).all(), (t, places)
            tried += 1
    e = encode('whole:4+pairs:2:1,3', whole, (whole,))[0]
    W, P = window_bits(e, 16, 2)
    units = bank_units('whole:4+pairs:2:1,3', whole, 16)
    assert len(units) == len(W)
    for u, w in zip(units, W):
        v = whole[:, [u[0][0] + 2 * p for p in range(13)]] - (whole[:, [u[0][1] + 2 * p for p in range(13)]] if len(u[0]) > 1 else 0)
        assert (w.reshape(-1, 13) == (v >= u[2])).all()
    print(f'discrete units: gains exact, {tried} comparisons built from gates are right for all numbers, the bank is right')
    # the signals kept during learning equal the units of the slots
    W = np.stack([free.bits(u) for u in free.unit])
    c = Circuit(6, 10, 30, 3, rng)
    learn(c, W, y, 13, rng, 150, 3, 20, .5, free)
    seen = []
    learn(c, np.stack([free.bits(u) for u in free.unit]), y, 13, rng, 30, 3, 20, .5, free, watch=lambda s, V: seen.append(all((V[i] == free.bits(u)).all() for i, u in enumerate(free.unit))))
    assert all(seen)
    print('learning: the slots always hold the bits of their units')
    # a run that is interrupted and continued ends as one that is not
    with tempfile.TemporaryDirectory() as folder:
        class Stop(Exception):
            pass

        def stop(step, V):
            if step == 34:
                raise Stop
        for batch in (0, 40):
            ends = []
            for cut in (False, True):
                for watch in ([stop, None] if cut else [None]):
                    r2 = np.random.default_rng(5)
                    f2 = Free(free.x, 40, 6, free.window, free.stride, free.P, '4:7:2', .5, r2, free.grid, free.top)
                    f2.unit[:6] = free.unit[:6]
                    c2 = Circuit(40, 10, 30, 3, r2)
                    try:
                        learn(c2, np.stack([f2.bits(u) for u in f2.unit]), y, free.P, r2, 80, 3, 20, .5, f2, batch=batch, state=State(f'{folder}/{batch}', 0.) if cut else None, watch=watch)
                    except Stop:
                        continue
                    ends.append((c2, f2, r2.random()))
            (a1, f1, z1), (a2, f2, z2) = ends
            assert z1 == z2 and all((u == v).all() for u, v in ((a1.A, a2.A), (a1.B, a2.B), (a1.T, a2.T)))
            assert all((u[0] == v[0]).all() and (u[1] == v[1]).all() and u[2] == v[2] for u, v in zip(f1.unit, f2.unit))
    print('a run that is interrupted and continued ends exactly like one that is not')
    # class shares and a loss at every position: the effect of single flips against a separate evaluation in plain numpy
    E, P, J, d, scale, pooled, local, keen, tried = 12, 5, 4, 10, np.float32(.4), .7, .6, 1.7, 0
    X = rng.integers(0, 2, (d, E * P)).astype(np.uint8)
    goal, aim = (rng.dirichlet(np.ones(J) * .5, n).T.astype(np.float32) for n in (E, E * P))
    for _ in range(3):
        c = Circuit(d, J, 20, 4, rng)

        def direct(change=None):
            V = list(X.astype(int))
            for k in range(c.K):
                v = c.T[k] >> (V[c.A[k]] + 2 * V[c.B[k]]) & 1
                if change and change[0] == k:
                    v = v.copy()
                    v[change[1]] = change[2]
                V.append(v)
            s = (2 * np.stack(V[-J * c.votes:]) - 1).reshape(J, c.votes, E * P).sum(1) * float(scale)
            cross = lambda z, t: float((np.log(np.exp(z).sum(0)) - (t * z).sum(0)).sum())
            return pooled * cross(s.reshape(J, E, P).sum(2), goal) + local * cross(keen * s, aim)
        n, C, top = get_num_threads(), E * P, c.at[-1]
        V, S, live = np.zeros((top, C), np.uint8), np.zeros((J, C), np.int16), np.zeros(top, bool)
        V[:d] = X
        forward(d, c.at, c.A, c.B, c.T, V, c.votes, S)
        liveness(d, c.at, c.A, c.B, c.T, live)
        Z, prob, near, q = np.zeros((J, E), np.int64), np.zeros((J, E), np.float32), np.zeros((J, C), np.float32), np.zeros((c.K, C), np.float32)
        pool(S, P, Z)
        assert abs(pooled * soft_loss(Z, goal, scale, prob) + local * soft_loss(S, aim, np.float32(keen * scale), near) - direct()) < 1e-3
        buffers = np.zeros((n, top, C), np.uint8), np.zeros((n, top), np.uint8), np.zeros((n, top), np.int64), np.zeros((n, J, C), np.int16)
        args = d, c.at, c.A, c.B, c.T, V, live, live, c.votes, P, prob
        soft_effects(*args, goal, scale, np.float32(pooled), near, aim, np.float32(local), np.float32(keen), *buffers, q)
        for g in np.flatnonzero(live[d:]):
            for i in rng.integers(0, C, 6):
                assert abs(direct((g, i, 0)) - direct((g, i, 1)) - q[g, i]) < 1e-3, (g, i)
                tried += 1
        # shares of 0 and 1 are classes: the same as before
        classes, q2 = rng.integers(0, J, E), np.zeros_like(q)
        hard = np.eye(J, dtype=np.float32)[classes].T
        assert abs(softmax(Z, classes, scale, prob) - soft_loss(Z, hard, scale, prob)) < 1e-3
        effects(*args, classes, scale, *buffers, q)
        soft_effects(*args, hard, scale, np.float32(1), near, aim, np.float32(0), np.float32(1), *buffers, q2)
        assert np.abs(q - q2)[live[d:]].max() < 1e-4
    print(f'{tried} flips with class shares and a loss per position: the effect on the loss is right')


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
    p.add_argument('--held', type=int, default=0, help='measure on so many examples kept out of the training part, not on the test curves')
    p.add_argument('--pool', type=int, default=0, help='draw so many training examples and use the first --examples: the same held ones for all sizes')
    p.add_argument('--rest', action='store_true', help='measure on the examples of --pool that are not learned from as well: they come first, then the test curves or those of --held')
    p.add_argument('--round', type=int, default=0, help='bits per number, 0: real numbers')
    p.add_argument('--grid', type=int, default=0, help='free units are comparisons of whole numbers with thresholds on this grid')
    p.add_argument('--batch', type=int, default=0, help='learn on so many examples at a time, 0: all')
    p.add_argument('--price', type=float, default=0., help='nats per gate and free unit in use')
    p.add_argument('--votes', default='', help='file for the votes on the measured curves')
    p.add_argument('--teacher', default='', help='networks saved by window --exact --save, with commas; learn their mean')
    p.add_argument('--soft', type=float, default=1., help='share of the teacher in the class probabilities, the rest from the labels')
    p.add_argument('--temper', type=float, default=1., help='divides the votes of the teacher')
    p.add_argument('--pooled', type=float, default=1., help='weight of the loss of the curves')
    p.add_argument('--local', type=float, default=0., help='weight of the loss of every single position against the teacher')
    p.add_argument('--keen', type=float, default=1., help='sharpness of the votes in that loss, compared with the loss of the curves')
    p.add_argument('--extra', type=int, default=0, help='so many more curves made from the training curves')
    p.add_argument('--kind', default='small', choices=['small', 'mix'], help='small changes, or mixtures of two curves')
    p.add_argument('--exact', action='store_true', help='window: read exactly the bits of the window of the circuit')
    p.add_argument('--save', default='', help='window --exact: file for the weights')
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
        print(f'train {r[:, 0].mean():.1f}% {"held" if a.held else "test"} {r[:, 1].mean():.1f}% (each {" ".join(f"{v:.1f}" for v in r[:, 1])}) | size {r[:, 2].mean():.0f} | inputs {r[0, 3]:.0f}, used {r[:, 4].mean():.0f} | {r[:, 5].mean():.0f} s{'' if np.isnan(r[:, 6]).any() else f' | gates for the inputs {r[:, 6].mean():.0f}'}')
