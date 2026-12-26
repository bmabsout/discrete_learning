"""
Does a circuit learn a second task from fewer examples when it may use the gates of a first one?

A circuit is judged by its loss in nats on the examples plus --price times the length of its description:
  an old gate as it is     0 (who reads it pays for the address, as for any wire)
  a changed old gate       ln(old gates) + ln 7 for which parts differ + the parts that differ. Gates that read it follow for free
  a new gate               ln 16 for the table + ln(signals it can read) for each wire that the table really reads
  a vote                   a gate too. An empty slot (table 0) costs nothing and says the same for every class, so the
                           number of votes is learned. With it `scale`, what one vote is worth: steps of 2^(1/4)
Only gates that a vote depends on are described; what falls out of use is refunded.

One step: a gate at work or an empty slot; its exact effects on a random half of the examples (batch_effects of
fast_place.py); the best wire and table by gain minus growth of the description, new gates that come along included; then
the change is made if loss + length on ALL examples does not go up. --judge others: if the gain on the half that did not
propose, times 2, pays for the growth.

Signals: inputs, old gates (those at work in the first circuit, its votes too), new gates in three layers, vote slots.
Old gates are kept up to date whether they are at work or not. An old gate that falls out of use becomes the original again.

Tasks, on the curves of fast_place.py (the thresholds of the input bits come from all 16000 curves, without their classes):
  low    first the classes 0-4, then 5-9          high   the other way round
  turned first the classes 0-4, then the same ones with the second half of the curve upside down

  python library.py check
  python library.py first OUT --task low --data 7 --seconds 600 [--price 1]
  python library.py second OUT --task low --data 7 --arm ARM --few 10 --draw 1 --seconds 60
  python library.py net_first OUT --task low --data 7 --net cnn_bits
  python library.py net_second OUT --task low --data 7 --net cnn_bits --arm nothing|tuned|frozen|kept|first --few 10 --draw 1 ...
OUT: folder with the first circuits and networks. With KEEP_CIRCUIT=FOLDER every finished circuit is saved; KEEP_BITS=FOLDER keeps the prepared curves. --held: errors on 2000 unused curves, not on the test curves (for tuning).
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
from numba import njit

import discover_sharing as ds
import fast_place as fp
from fast_place import Fast, batch_effects, best_change, classes, compute_whole, count_votes, decide, fetch, find_cone, find_live, pack
from structure_descent import kind

LN16, LN7 = np.log(16), np.log(7)
READS = np.array([[kind(t) & 1, kind(t) >> 1] for t in range(16)], bool)  # which wires a table reads
ARMS = {  # library, price, new gates, changes of old gates
    'library': (True, 1., True, True), 'nothing': (False, 1., True, False), 'nothing0': (False, 0., True, False),
    'votes': (True, 1., False, False), 'votes0': (True, 0., False, False), 'further': (True, 0., False, True),
    'library0': (True, 0., True, True), 'library.1': (True, .1, True, True), 'nothing.1': (False, .1, True, False)}


# The gain of a proposal is the sum over the positions, as if each changed alone. For a class with no votes yet this favours
# signals that are on nearly everywhere, whose real gain is negative, for ever: three classes of the half mirrored task stayed
# without any vote (loss 1453 = 900 ln 5). So a class with fewer votes than this, whose proposal failed, also tries a random vote
FEW = 10


class Grown:
    """Shape and gates of a circuit: old gates (A, B, T, below), new ones in 3 layers of `width`, `votes` empty slots per class"""

    def __init__(self, d, J, old, width, votes):
        self.d, self.J, self.votes = d, J, votes
        n = len(old[0]) if old else 0
        self.first, self.slots = d + n, d + n + 3 * width  # first new gate, first vote slot
        self.at = np.array([0, d, self.slots, self.slots + J * votes])  # what Fast reads of it: the end and the start of the votes
        self.K = self.at[-1] - d
        self.below = np.concatenate([old[3] if old else np.zeros(0, int), self.first + width * np.repeat(np.arange(3), width), np.full(J * votes, self.slots)]).astype(np.int64)
        self.A, self.B, self.T = (np.concatenate([old[i] if old else np.zeros(0, int), np.zeros(self.K - n, int)]).astype(np.int64) for i in range(3))
        self.old = tuple(w[:n].copy() for w in (self.A, self.B, self.T))
        self.n = n


@njit(cache=True)
def cost(i, a, b, t, d, n, slots, below, A0, B0, T0):
    """Nats of gate i of the circuit if it is (a, b, t)"""
    ra, rb = kind(t) & 1, kind(t) >> 1
    if i < n:
        x = (LN16 if t != T0[i] else 0.) + (np.log(below[i]) if ra and a != A0[i] else 0.) + (np.log(below[i]) if rb and b != B0[i] else 0.)
        return x + np.log(n) + LN7 if x else 0.
    if t == 0 and d + i >= slots:
        return 0.
    return LN16 + (ra + rb) * np.log(below[i])


@njit(cache=True)
def length(live, A, B, T, d, n, slots, below, A0, B0, T0):
    s = 0.
    for i in range(len(A)):
        if live[d + i]:
            s += cost(i, A[i], B[i], T[i], d, n, slots, below, A0, B0, T0)
    return s


class Learner(Fast):
    def __init__(self, c, W, y, price=1., grow=True, edit=True, judge='all', batch=0, wires=128, sharp=1.4, turn=None):
        """turn: also learn what one vote is worth. By default with a price only: without one it grows for ever"""
        self.price, self.grow, self.edit, self.judge, self.turn = price, grow, edit, judge, price > 0 if turn is None else turn
        self.kept = np.zeros(c.at[-1], bool)
        self.kept[c.d:c.first] = True
        self.half, self.unit = None, 0.
        super().__init__(c, W, y, sharp, batch, .5, wires)
        self.unit = self.scale  # what a vote is worth when all slots are used
        self.worth(self.scale)
        self.shape = (c.d, c.n, c.slots, c.below, *c.old)

    def look(self):
        super().look()
        c = self.c
        self.kept = self.live.copy()
        self.kept[c.d:c.first] = True
        self.busy = self.at_work[(self.at_work < c.slots) | (c.T[self.at_work - c.d] > 0)]  # not the empty slots
        if not self.edit:
            self.busy = self.busy[self.busy >= c.first]
        self.empty = c.slots + np.flatnonzero(c.T[c.slots - c.d:] == 0)

    def nats(self, live=None):
        c = self.c
        return length(self.live if live is None else live, c.A, c.B, c.T, *self.shape)

    def nats_with(self, g, a, b, t):
        """Length of the description if gate g were (a, b, t)"""
        c, i = self.c, g - self.d
        was = c.A[i], c.B[i], c.T[i]
        c.A[i], c.B[i], c.T[i] = a, b, t
        live = np.zeros_like(self.live)
        find_live(self.d, self.last, c.A, c.B, c.T, live)
        out = self.nats(live)
        c.A[i], c.B[i], c.T[i] = was
        return out

    def draw(self, rng, top, size):
        """Signals under `top`: a third each inputs, old gates and new ones, half of these at work. What there is none of goes to the rest"""
        c = self.c
        live = self.at_work[self.at_work >= c.first]
        live = live[live < min(top, c.slots)]
        parts = [(0, c.d), (c.d, min(top, c.first))] + ([(c.first, top)] if self.grow else [])
        parts = [p for p in parts if p[1] > p[0]]
        which, out = rng.integers(0, len(parts), size), np.zeros(size, int)
        for j, (lo, hi) in enumerate(parts):
            m = which == j
            out[m] = rng.integers(lo, hi, m.sum())
            if lo == c.first and len(live):
                m &= rng.random(size) < .5
                out[m] = live[rng.integers(0, len(live), m.sum())]
        return out

    def renew(self, rng, free):
        """New random gates at the free places. They read inputs, old gates and new gates at work"""
        c = self.c
        for k in free:
            i = k - c.d
            live = self.at_work[(self.at_work >= c.first) & (self.at_work < c.below[i])]
            for w in (c.A, c.B):
                j = rng.integers(1 + (c.n > 0) + (len(live) > 0))
                if j == 0:
                    w[i] = rng.integers(0, c.d)
                elif j == 1 and c.n:
                    w[i] = rng.integers(c.d, c.first)
                else:
                    w[i] = live[rng.integers(len(live))]
            c.T[i] = rng.integers(1, 15)

    def propose(self, rng, g):
        c, d, i = self.c, self.d, g - self.d
        a0, b0, t0 = c.A[i], c.B[i], c.T[i]
        if g >= c.slots and t0 == 0:  # an empty slot has no wires worth keeping
            a0, b0 = self.draw(rng, c.below[i], 2)
        side = rng.integers(2)
        now, other = (a0, b0) if side == 0 else (b0, a0)
        cand = np.concatenate([[now], self.draw(rng, c.below[i], self.wires)])
        need = np.append(cand, other)
        free = np.unique(need[(need >= d) & ~self.kept[need]])
        self.renew(rng, free)
        some = self.take_groups < self.n_groups
        groups = np.sort(rng.choice(self.n_groups, self.take_groups, replace=False)) if some else np.arange(self.n_groups)
        if some:  # so many examples that a batch is a small part of them
            many = min(self.E, 64 * fp.GROUP * self.take_groups)
        else:
            self.half = rng.permutation(self.E) < (self.E + 1) // 2
            self.weight[:self.E] = self.half
            many = self.half.sum()
        n = find_cone(d, c.A, c.B, self.live, g, self.cone, self.moved)
        self.have[:] = False
        batch_effects(d, self.last, c.A, c.B, c.T, self.V, g, self.cone, n, c.votes, groups, self.Z, self.total, self.y, self.weight, self.power, self.scale, self.U, self.have, self.D, self.moved, self.shift, self.sums, self.gold, self.G, self.r, self.on)
        fetch(self.V, d, need, self.kept, c.A, c.B, c.T, groups, self.U, self.have)
        best_change(self.U, cand, other, self.r, self.ro, self.value)
        self.n = n
        value = self.value * (self.E / many)
        if self.price:
            value = value - self.price * self.growth(g, side, cand, other, now)
        s, t = np.unravel_index(value.argmax(), value.shape)
        wire = cand[s] if READS[t, 0] else now
        return (wire, other, t) if side == 0 else (other, wire, ds.swap(t))

    def growth(self, g, side, cand, other, now):
        """[candidate, table]: the change of the length up to a constant. Two wires to the same free gate, or that keep the same gates at work, are counted twice"""
        c, d, i = self.c, self.d, g - self.d
        turned = [t if side == 0 else ds.swap(t) for t in range(16)]
        lib = i < c.n
        A0 = B0 = -1
        if lib:
            A0, B0, T0 = (w[i] for w in c.old)
            if side:
                A0, B0 = B0, A0
        word = np.log(c.below[i])
        enter = np.zeros(len(cand) + 1)
        for j, k in enumerate(np.append(cand, other)):
            if k >= d and not self.kept[k]:
                enter[j] = cost(k - d, c.A[k - d], c.B[k - d], c.T[k - d], *self.shape)
        t0 = c.T[i] if side == 0 else ds.swap(c.T[i])
        # what falls out of use if the gate no longer reads this wire
        without = [0., 0.]
        if READS[t0].any():
            here = self.nats()
            own = cost(i, c.A[i], c.B[i], c.T[i], *self.shape)
            for w in range(2):
                if READS[t0, w]:
                    keep = (12 if READS[t0, 1] else 0) if w == 0 else (10 if READS[t0, 0] else 0)  # a table that reads only the other wire
                    x = keep if side == 0 else ds.swap(keep)
                    without[w] = here - own - self.nats_with(g, c.A[i], c.B[i], x) + cost(i, c.A[i], c.B[i], x, *self.shape)
        out = np.zeros((len(cand), 16))
        for t in range(16):
            ra, rb = READS[t]
            if lib:
                x = (LN16 if turned[t] != T0 else 0.) + (word * (cand != A0) if ra else 0.) + (word if rb and other != B0 else 0.)
                x = np.where(x > 0, x + np.log(c.n) + LN7, 0.)
            else:
                x = np.full(len(cand), 0. if t == 0 and g >= c.slots else LN16 + word * (int(ra) + int(rb)))
            out[:, t] = x + ra * enter[:-1] + rb * enter[-1] - (without[0] * (cand != now) if ra else without[0]) - (0. if rb else without[1])
        return out

    def test(self, g, a, b, t):
        c, d = self.c, self.d
        for k in {a, b}:
            if k >= d and not self.kept[k]:
                compute_whole(self.V, k, c.A[k - d], c.B[k - d], c.T[k - d])
        decide(d, self.last, c.A, c.B, c.T, self.V, g, a, b, t, self.cone, self.n, c.votes, self.N, self.moved, self.delta, self.touched, False, self.on)
        self.new[:] = self.Z
        for j in np.flatnonzero(self.touched):
            self.new[j] += self.delta[j]
        return self.measure(self.new, self.total2, self.each2)

    def accept(self, g, a, b, t, loss):
        c, d = self.c, self.d
        self.n = find_cone(d, c.A, c.B, self.kept, g, self.cone, self.moved)  # old gates out of use follow too
        super().accept(g, a, b, t, loss)
        back = [i for i in range(c.n) if not self.live[d + i] and any(w[i] != o[i] for w, o in zip((c.A, c.B, c.T), c.old))]
        if back:
            for w, o in zip((c.A, c.B, c.T), c.old):
                w[back] = o[back]
            stale = np.zeros(d + c.n, bool)
            for i in range(c.n):
                if i in back or stale[c.A[i]] or stale[c.B[i]]:
                    stale[d + i] = True
                    compute_whole(self.V, d + i, c.A[i], c.B[i], c.T[i])

    def measure(self, Z, total, each):
        """power[m + z] is exp(scale (z + m) - 300), so that few votes may be worth much. What this adds to every loss is taken off"""
        return super().measure(Z, total, each) - (self.E * (self.c.votes * self.P * self.scale - 300) if self.unit else 0)

    def worth(self, scale):
        self.scale = scale
        m = (len(self.power) - 1) // 2
        self.power = np.exp(np.minimum(np.arange(0, 2 * m + 1) * scale - 300, 700))
        self.G = (np.exp(np.minimum(2 * scale * np.arange(-self.c.votes, self.c.votes + 1), 88)) - 1).astype(np.float32)
        self.loss = self.measure(self.Z, self.total, self.each)

    def step(self, rng):
        c = self.c
        if self.turn and self.tries % 50 == 49:
            was, loss = self.scale, self.loss
            new = was * 2 ** rng.choice([-.25, .25])
            m = (len(self.power) - 1) // 2
            if new * (int(self.Z[:, :self.E].max()) + m) < 900 and new < 20 * self.unit:
                self.worth(new)
                if self.loss > loss:
                    self.worth(was)
        self.tries += 1
        few = False
        slot = len(self.empty) and (rng.random() < .5 or not len(self.busy))
        if slot:
            j = rng.integers(c.J)
            mine = self.empty[(self.empty - c.slots) // c.votes == j]
            if not len(mine):
                return
            g = mine[0]
            few = c.votes - len(mine) < FEW
        else:
            g = self.busy[rng.integers(len(self.busy))]
        i = g - self.d
        a, b, t = self.propose(rng, g)
        if not self.attempt(g, a, b, t) and few:
            a, b = self.draw(rng, c.below[i], 2)
            self.renew(rng, np.unique([k for k in (a, b) if k >= self.d and not self.kept[k]]).astype(int))
            self.attempt(g, a, b, rng.integers(1, 15))

    def attempt(self, g, a, b, t):
        """Gate g becomes (a, b, t) if that pays, tested exactly"""
        c, i = self.c, g - self.d
        if (a, b, t) == (c.A[i], c.B[i], c.T[i]) or t == c.T[i] == 0:
            return False
        self.tested += 1
        loss = self.test(g, a, b, t)
        more = self.price * (self.nats_with(g, a, b, t) - self.nats()) if self.price else 0.
        if self.judge == 'all' or self.half is None:
            gain = self.loss - loss
        else:
            rest = ~self.half
            gain = (self.each[:self.E][rest].sum() - self.each2[:self.E][rest].sum()) * self.E / rest.sum()
        if gain - more < -1e-3:
            return False
        self.accept(g, a, b, t, loss)
        self.accepted += 1
        return True


def reuse(s):
    """What the circuit consists of"""
    c = s.c
    changed = np.zeros(c.K, bool)
    for w, o in zip((c.A, c.B, c.T), c.old):
        changed[:c.n] |= w[:c.n] != o
    live, layer = s.live[c.d:], c.layer
    old = [[int((live[:c.n] & (layer == l)).sum()), int((live[:c.n] & changed[:c.n] & (layer == l)).sum()), int((layer == l).sum())] for l in range(4)] if c.n else []
    each = np.array([cost(i, c.A[i], c.B[i], c.T[i], *s.shape) if live[i] else 0. for i in range(c.K)])
    spent = [round(float(w.sum()), 1) for w in (each[c.slots - c.d:], each[c.n:c.slots - c.d], each[:c.n])]
    slots = np.flatnonzero(c.T[c.slots - c.d:]) + c.slots - c.d
    direct = [0, 0, 0]
    for i in slots:
        for w, r in zip((c.A[i], c.B[i]), READS[c.T[i]]):
            if r:
                direct[0 if w < c.d else 1 if w < c.first else 2] += 1
    return dict(old=old, new=int(live[c.n:c.slots - c.d].sum()), n_votes=len(slots), votes_read=direct, nats=round(float(s.nats()), 1), nats_votes=spent[0], nats_new=spent[1], nats_changed=spent[2])


def learn(make, rng, seconds, watch=None):
    """
    make() gives a fresh learner with its final price. Without a price it just learns. With one, single gates that must pay
    at once from an empty circuit end in a poor place (loss + length 1735 where 1041 was found), so there are several starts
    and the lowest loss + length at the full price counts:
      rising    80% of the time: the price rises from 1/100 of itself (to 70% of this time), then stays. Only then what a vote is worth is learned
      at once   20%: at the full price, what a vote is worth learned all the time
      old first instead of `rising` if there are old gates: new gates and changes of old ones only when the price has risen
                (with both from the start 1290 was found where old gates alone reached 775)
    """
    best, spent, one = None, 0., make()
    starts = [('rising', .8), ('at once', .2)] if one.price else [('', 1.)]
    if one.price and one.c.n and one.grow:
        starts = [('old first', .8), ('at once', .2)]
    for start, share in starts:
        s, begin = make(), time.perf_counter()
        full, grow, edit, rising = s.price, s.grow, s.edit, start in ('rising', 'old first')
        while True:
            now = time.perf_counter() - begin
            if now >= share * seconds:
                break
            if rising:
                s.price, s.turn = full * .01 ** max(0., 1 - now / (.7 * share * seconds)), now > .7 * share * seconds
                if start == 'old first' and s.grow != (grow and s.turn):
                    s.grow, s.edit = grow and s.turn, edit and s.turn
                    s.look()
            if watch:
                begin += watch(s, spent + now)
            s.step(rng)
        s.price, s.objective, s.start = full, s.loss + full * s.nats(), start
        spent += share * seconds
        if best is None or s.objective < best.objective:
            best = s
    return best


def bits(task, data, second):
    """(X, y, test X, test y) of the first or the second task, classes 0-4; X (bits, examples, positions)"""
    a = argparse.Namespace(data=data, examples=16000, window=8, stride=1, encoding='levels:16+slope:16:1,2,3+compare:16:2,3,4', half_mirrored=task == 'turned' and second,
                           shuffled=False, half_shuffled=False, flip=0., place=True)
    path = os.environ.get('KEEP_BITS') and os.path.join(os.environ['KEEP_BITS'], f'{data}_{a.half_mirrored}.npz')
    if path and os.path.exists(path):
        with np.load(path) as f:
            X, Xt = (np.unpackbits(f[k], axis=0)[:640] for k in ('X', 'Xt'))
            y, yt = f['y'], f['yt']
    else:
        X, y, Xt, yt = ds.prepare(a)
        if path:
            part_of = f'{path}.{os.getpid()}.npz'
            np.savez(part_of, X=np.packbits(X, 0), Xt=np.packbits(Xt, 0), y=y, yt=yt)
            os.replace(part_of, path)
    assert len(X) == 640
    return part(X.transpose(1, 0, 2), y, Xt.transpose(1, 0, 2), yt, task, second)


def part(x, y, xt, yt, task, second):
    """The curves of the five classes of a task, examples first"""
    lo = {'low': (0, 5), 'high': (5, 0), 'turned': (0, 0)}[task][second]
    m, mt = (y >= lo) & (y < lo + 5), (yt >= lo) & (yt < lo + 5)
    return np.ascontiguousarray(x[m]), y[m] - lo, np.ascontiguousarray(xt[mt]), yt[mt] - lo


def choose(y, few, draw):
    """Numbers of the few curves, `few` of each class. The first 2000 curves are the held ones; smaller sets are part of the larger ones"""
    rng, out = np.random.default_rng(100 + draw), []
    for j in range(5):
        k = np.flatnonzero(y[2000:] == j) + 2000
        out.append(rng.permutation(k)[:few])
    return np.concatenate(out)


def few_curves(x, y, xt, yt, a):
    k = choose(y, a.few, a.draw)
    return x[k], y[k], *((x[:2000], y[:2000]) if a.held else (xt, yt))


def compact(c):
    """The gates of a circuit that are at work: (A, B, T, below), and their layers"""
    live = np.zeros(c.at[-1], bool)
    find_live(c.d, c.at[-2], c.A, c.B, c.T, live)
    live[c.d:] &= ~((c.T == 0) & (np.arange(c.K) + c.d >= c.at[-2]))  # empty slots
    k = np.flatnonzero(live[c.d:])
    name = np.zeros(c.at[-1], int)
    name[:c.d] = np.arange(c.d)
    name[c.d + k] = c.d + np.arange(len(k))
    starts = np.unique(c.below)  # in both kinds of circuit a layer is known by what it can read
    layer = np.searchsorted(starts, c.below[k])
    below = np.array([c.d + (k + c.d < b).sum() for b in starts])[layer]
    A, B = (np.where(READS[c.T[k], i], name[w[k]], 0) for i, w in enumerate((c.A, c.B)))
    return (A, B, c.T[k], below), layer


def first(a):
    x, y, xt, yt = bits(a.task, a.data, False)
    x, xt = x.transpose(1, 0, 2), xt.transpose(1, 0, 2)
    rng, order = np.random.default_rng(a.seed), np.random.default_rng(12345).permutation(len(y))
    W, y = pack(x, order), y[order]
    if a.price:
        s = learn(lambda: Learner(Grown(len(x), 5, None, 512, 103), W, y, a.price, batch=4096), rng, a.seconds)
        c = s.c
    else:
        c = fp.Circuit(len(x), 5, 512, 4, rng)
        s, begin = Fast(c, W, y, 1.4, 4096), time.perf_counter()
        while time.perf_counter() - begin < a.seconds:
            s.step(rng)
    old, layer = compact(c)
    train, test = fp.wrong(c, W, y), fp.wrong(c, pack(xt), yt)
    with open(name(a), 'wb') as f:
        pickle.dump((old, layer, 5 * [0]), f)
    say(a, train=train, test=test, loss=round(s.loss, 1), gates=np.bincount(layer).tolist(), tries=s.tries, accepted=s.accepted, nats=round(float(s.nats()), 1) if a.price else None)


def name(a, what='circuit'):
    return os.path.join(a.out, f'{what}_{a.task if a.task != "turned" else "low"}_{a.data}' + (f'_price{a.price:g}' if what == 'circuit' and a.price else ''))


def say(a, **more):
    print(json.dumps({**{k: v for k, v in vars(a).items() if k != 'out'}, **{k: round(v, 3) if isinstance(v, float) else v for k, v in more.items()}}), flush=True)


def second(a):
    x, y, xt, yt = few_curves(*bits(a.task, a.data, True), a)
    x, xt = x.transpose(1, 0, 2), xt.transpose(1, 0, 2)
    lib, price, grow, edit = ARMS[a.arm]
    old, layer = None, None
    if lib:
        with open(name(a), 'rb') as f:  # our own file
            old, layer, _ = pickle.load(f)
    rng = np.random.default_rng(1000 * a.draw + a.seed)
    warm()
    W, Wt, track, marks = pack(x), pack(xt), [], [t for t in (5, 10, 20, 40, 80, 160, 320) if t < a.seconds]

    def make():
        c = Grown(len(x), 5, old, 512, a.votes)
        c.layer = layer
        return Learner(c, W, y, price, grow, edit, a.judge)

    def watch(s, now):
        """Notes the error now and then; returns the time this took"""
        pause = time.perf_counter()
        if marks and now >= marks[0]:
            track.append((marks.pop(0), round(fp.wrong(s.c, Wt, yt), 2), round(s.loss), round(float(s.nats()))))
        if a.path and s.price < price and now >= a.seconds * len(path) / 90:  # while the price rises
            path.append((round(s.price, 4), round(fp.wrong(s.c, Wt, yt), 2), round(s.loss, 1), round(float(s.nats()), 1)))
        return time.perf_counter() - pause
    path = []
    s = learn(make, rng, a.seconds, watch)
    if os.environ.get('KEEP_CIRCUIT'):  # what it was made of, to look at later
        with open(os.path.join(os.environ['KEEP_CIRCUIT'], f'{a.task}_{a.data}_{a.arm}_{a.few}_{a.draw}'), 'wb') as f:
            pickle.dump(dict(A=s.c.A, B=s.c.B, T=s.c.T, old=s.c.old, below=s.c.below, layer=layer, first=s.c.first, slots=s.c.slots, scale=s.scale), f)
    say(a, train=fp.wrong(s.c, W, y), error=fp.wrong(s.c, Wt, yt), objective=round(s.objective, 1), loss=round(s.loss, 1), start=s.start, scale=round(s.scale / s.unit, 2), tries=s.tries, accepted=s.accepted, track=track, **({'path': path} if a.path else {}), **reuse(s))


def warm():
    """Compiles everything outside the measured time"""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, (12, 60, 3), np.uint8)
    s = Learner(Grown(12, 5, None, 8, 3), pack(X), rng.integers(0, 5, 60), .1, wires=128)
    for _ in range(30):
        s.step(rng)


# networks

def net_bits(net, task, data, second):
    import real_net
    x, y, xt, yt = real_net.load(net, 'half-mirrored' if task == 'turned' and second else 'ordinary', data)
    return part(x, y, xt, yt, task, second)


def net_make(net, channels, width):
    import torch
    import real_net
    m = real_net.make(net, channels, width)
    body = m.net if net == 'window' else m
    body[-1] = torch.nn.Linear(width, 5)
    return m, body[-1]


def net_learn(m, params, x, y, rate, decay, steps, arm=''):
    import torch
    o = torch.optim.AdamW(params, rate, weight_decay=decay)
    x, y = torch.tensor(x), torch.tensor(y).long()
    begin, step = time.perf_counter(), 0
    m.train(arm not in ('frozen', 'first'))  # what does not learn stays as it was, batch norm included
    if arm == 'first':
        for w in first_block(m):
            w.train()
    while step < steps:
        for i in torch.randperm(len(x)).split(100):
            if len(i) < 2 or step >= steps:
                continue
            f, step = step / steps, step + 1
            for g in o.param_groups:
                g['lr'] = rate * min(1, f / .05 + .01) * (.5 + .5 * np.cos(np.pi * f))
            o.zero_grad()
            torch.nn.functional.cross_entropy(m(x[i].float()), y[i]).backward()
            o.step()
    m.eval()
    return time.perf_counter() - begin


def net_wrong(m, x, y):
    import torch
    with torch.no_grad():
        z = torch.cat([m(p.float()) for p in torch.as_tensor(x).split(500)]).argmax(1).numpy()
    return 100 * float((z != y).mean())


def net_first(a):
    import torch
    torch.set_num_threads(1), torch.manual_seed(a.seed)
    x, y, xt, yt = net_bits(a.net, a.task, a.data, False)
    m, _ = net_make(a.net, x.shape[1], a.width)
    s = net_learn(m, m.parameters(), x, y, a.rate, a.decay, a.steps)
    torch.save(m.state_dict(), name(a, a.net + f'_{a.width}'))
    say(a, train=net_wrong(m, x, y), test=net_wrong(m, xt, yt), took=round(s, 1))


def first_block(m):
    """The first layer, with its batch norm if it has one"""
    import torch
    body = m.net if hasattr(m, 'net') else m
    return [body[0]] + ([body[1]] if isinstance(body[1], torch.nn.BatchNorm1d) else [])


def net_start(a, channels, width):
    """The network that a second task starts from, and the weights that it may change"""
    import torch
    m, last = net_make(a.net, channels, width)
    if a.arm != 'nothing':
        m.load_state_dict(torch.load(name(a, a.net + f'_{width}'), weights_only=True))
        if a.arm not in ('kept', 'first'):
            last.reset_parameters()
    if a.arm in ('frozen', 'first'):
        params = [p for w in ([last] if a.arm == 'frozen' else first_block(m)) for p in w.parameters()]
        for p in m.parameters():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
        return m, params
    return m, list(m.parameters())


def net_second(a):
    """For `turned`, where the classes stay the same: --arm kept, fine-tuned with the old last layer, and first, only the first layer learns (Lee et al. 2023, arXiv 2210.11466)"""
    import torch
    torch.set_num_threads(1)
    x, y, xt, yt = few_curves(*net_bits(a.net, a.task, a.data, True), a)
    for width, rate, decay, steps in a.settings:
        torch.manual_seed(1000 * a.draw + a.seed)
        m, params = net_start(a, x.shape[1], int(width))
        s = net_learn(m, params, x, y, rate, decay, int(steps), a.arm)
        say(argparse.Namespace(**{**vars(a), 'settings': [width, rate, decay, steps]}), train=net_wrong(m, x, y), error=net_wrong(m, xt, yt), took=round(s, 1))


def check():
    rng = np.random.default_rng(1)
    d, P, J = 14, 5, 5

    def data(E, seed):
        r = np.random.default_rng(seed)
        X = r.integers(0, 2, (d, E, P), np.uint8)
        a, b = (X[0] & X[1]).sum(1), (X[2] ^ X[3]).sum(1)
        return X, (np.minimum(a, 2) + 2 * (b > 2)).astype(int) % 5

    def values(c, X):
        V = list(X.astype(int))
        for i in range(c.K):
            V.append(c.T[i] >> (V[c.A[i]] + 2 * V[c.B[i]]) & 1)
        return V

    def plain(c, X, y, scale):
        V = values(c, X)
        Z = (2 * np.stack(V[-J * c.votes:]) - 1).reshape(J, c.votes, len(y), P).sum((1, 3)) * scale
        return float((np.log(np.exp(Z).sum(0)) - Z[y, np.arange(len(y))]).sum())

    def nats(c):
        """The description written out gate by gate, starting from the votes"""
        seen, todo, total = set(), [c.slots + k for k in range(J * c.votes) if c.T[c.slots - d + k]], 0.
        while todo:
            k = todo.pop()
            if k < d or k in seen:
                continue
            seen.add(k)
            i = k - d
            t, wires = c.T[i], []
            if any((t >> q & 1) != (t >> (q ^ 1) & 1) for q in range(4)):
                wires.append((c.A[i], c.old[0][i] if i < c.n else None))
            if any((t >> q & 1) != (t >> (q ^ 2) & 1) for q in range(4)):
                wires.append((c.B[i], c.old[1][i] if i < c.n else None))
            if i >= c.n:
                total += np.log(16) + len(wires) * np.log(c.below[i])
            else:
                parts = (t != c.old[2][i]) * np.log(16) + sum(w != o for w, o in wires) * np.log(c.below[i])
                total += parts + np.log(7 * c.n) if parts else 0
            todo += [w for w, _ in wires]
        return total, seen

    # a first circuit, without a price and with one; then every arm on top of it
    X, y = data(900, 2)
    for priced in (False, True):
        r = np.random.default_rng(3)
        if priced:
            c = Grown(d, J, None, 10, 5)
            s = Learner(c, pack(X), y, .3, wires=30)
        else:
            c = fp.Circuit(d, J, 25, 4, r)
            s = Fast(c, pack(X), y, 1.4, 0, wires=30)
        for _ in range(1500):
            s.step(r)
        old, layer = compact(c)
        small = Grown(d, J, old, 10, 5)
        # the compact circuit says at every signal what the original said
        V, U = values(c, X), values(small, X)
        live = np.zeros(c.at[-1], bool)
        find_live(d, c.at[-2], c.A, c.B, c.T, live)
        ks = [k for k in np.flatnonzero(live) if k >= d and not (k >= c.at[-2] and c.T[k - d] == 0)]
        assert len(ks) == small.n and all((V[k] == U[d + n]).all() for n, k in enumerate(ks)) and small.n > 5
        assert (small.old[0] < old[3]).all() and (small.old[1] < old[3]).all() and (old[3] <= d + np.arange(small.n)).all()
        for arm, (lib, price, grow, edit) in ARMS.items():
            for judge in ('all', 'others'):
                E = 230
                x2, y2 = data(E, 5)
                y2 = (y2 + (x2[4] & x2[0]).sum(1).astype(int) // 2) % 5
                c = Grown(d, J, old if lib else None, 10, 5)
                c.layer = layer
                r = np.random.default_rng(4)
                s = Learner(c, pack(x2), y2, price * .1, grow, edit, judge, wires=30)
                start, worst, edits, resets, best = s.loss, 0., 0, 0, s.loss
                for step in range(700):
                    before = s.loss + s.price * s.nats()
                    s.step(r)
                    after = s.loss + s.price * s.nats()
                    if judge == 'all':
                        assert after <= before + 1.1e-3 + 1e-6 * abs(before), (arm, before, after)
                    if step % 10 == 0 or step == 699:
                        assert abs(plain(c, x2, y2, s.scale) - s.loss) < 1e-4 * max(1, s.loss), (arm, step, plain(c, x2, y2, s.scale), s.loss)
                        full, seen = nats(c)
                        assert abs(full - s.nats()) < 1e-6
                        assert seen == set(np.flatnonzero(s.live[d:]) + d) - set(s.empty)
                        V = values(c, x2)
                        for k in np.flatnonzero(s.kept):  # everything that is kept is right, old gates out of use included
                            v = np.unpackbits(s.V[k].view(np.uint8), axis=1, bitorder='little')[:, :E].T
                            assert (v == V[k]).all(), (arm, step, k)
                        diff = [i for i in range(c.n) if any(w[i] != o[i] for w, o in zip((c.A, c.B, c.T), c.old))]
                        assert all(s.live[d + i] for i in diff) and (edit or not diff)
                        edits = max(edits, len(diff))
                        assert grow or not s.live[c.first:c.slots].any()
                assert abs(fp.wrong(c, pack(x2), y2) - 100 * (np.stack(values(c, x2)[-J * 5:]).reshape(J, 5, E, P).sum((1, 3)).argmax(0) != y2).mean()) < 1e-9
                assert s.loss < start - 5 and s.accepted > 3, (arm, start, s.loss)
                u = reuse(s)
                assert abs(u['nats_votes'] + u['nats_new'] + u['nats_changed'] - s.nats()) < .3
                print(f'first with{"" if priced else "out"} price, {arm}, judged on {judge}: loss {start:.0f} -> {s.loss:.0f}, {s.accepted} changes, up to {edits} old gates changed, {u["nats"]} nats, old {u["old"]}, new {u["new"]}, votes {u["n_votes"]}')
    # the growth that a proposal reckons with is the real one, for one candidate at a time and no shared gates
    c = Grown(d, J, old, 10, 5)
    c.layer, r = layer, np.random.default_rng(6)
    s, right, seen = Learner(c, pack(x2), y2, .05, wires=30), 0, 0
    for _ in range(400):
        s.step(r)
    for _ in range(300):
        g = s.busy[r.integers(len(s.busy))]
        i, side, t = g - d, r.integers(2), r.integers(16)
        now, other = (c.A[i], c.B[i]) if side == 0 else (c.B[i], c.A[i])
        cand = np.append(now, s.draw(r, c.below[i], 3))
        need = np.append(cand, other)
        s.renew(r, np.unique(need[(need >= d) & ~s.kept[need]]))
        G = s.growth(g, side, cand, other, now)
        def real(k, t):
            return s.nats_with(g, *((cand[k], other, t) if side == 0 else (other, cand[k], ds.swap(t))))
        t0 = c.T[i] if side == 0 else ds.swap(c.T[i])
        for k in range(4):
            seen += 1
            right += abs(G[k, t] - G[0, t0] - (real(k, t) - s.nats())) < 1e-6
    assert right > .8 * seen, (right, seen)
    print(f'growth of the length as the proposals reckon: right in {right} of {seen} cases (the rest share gates)')
    s = learn(lambda: Learner(Grown(d, J, old, 10, 5), pack(x2), y2, .1, wires=30), r, 4.)
    assert abs(s.loss + .1 * nats(s.c)[0] - s.objective) < 1e-3 and abs(plain(s.c, x2, y2, s.scale) - s.loss) < 1e-4 * s.loss
    print(f'with a schedule: loss + length {s.objective:.0f}, {s.start}, a vote is worth {s.scale / s.unit:.1f}')
    for y in (np.repeat(np.arange(5), 800)[np.random.default_rng(1).permutation(4000)],):
        a, b = choose(y, 10, 1), choose(y, 30, 1)
        assert set(a) < set(b) and min(b) >= 2000 and (np.bincount(y[b]) == 30).all()
    print('few curves: equally many of each class, smaller sets inside the larger ones, never the held ones')
    # networks: the curves of the circuits; what is frozen stays, what starts from the first task starts there
    import tempfile
    import torch
    for task in ('high', 'turned'):
        x, y, xt, yt = bits(task, 7, True)
        for net in ('window', 'cnn_bits'):
            u, v, ut, vt = net_bits(net, task, 7, True)
            assert (v == y).all() and (vt == yt).all() and set(y) == set(range(5)) and (net != 'window' or (u == x).all() and (ut == xt).all())
    with tempfile.TemporaryDirectory() as out:
        for net in ('window', 'cnn_bits'):
            a = argparse.Namespace(out=out, net=net, task='low', data=7)
            u, v, _, _ = net_bits(net, 'low', 7, True)
            torch.manual_seed(1)
            old, _ = net_make(net, u.shape[1], 16)
            torch.save(old.state_dict(), name(a, net + '_16'))
            for a.arm in ('tuned', 'frozen', 'kept', 'first'):
                m, params = net_start(a, u.shape[1], 16)
                keys = list(m.state_dict())
                same = lambda: [k for k in keys if torch.equal(m.state_dict()[k], old.state_dict()[k])]
                assert same() == (keys if a.arm in ('kept', 'first') else keys[:-2])
                net_learn(m, params, u[:100], v[:100], .01, .3, 5, a.arm)
                head = {'window': 2, 'cnn_bits': 7}[net]  # weight and bias; with batch norm two more and its three running numbers
                assert same() == {'frozen': keys[:-2], 'first': keys[head:]}.get(a.arm, [])
    print('networks: the same curves and classes as the circuits; frozen ones change only the last layer, --arm first only the first')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'first', 'second', 'net_first', 'net_second'])
    p.add_argument('out', nargs='?')
    p.add_argument('--task', choices=['low', 'high', 'turned'], default='low')
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--seconds', type=float, default=60)
    p.add_argument('--price', type=float, default=0., help='of the FIRST circuit; also says which one the second task uses')
    p.add_argument('--arm', default='library')
    p.add_argument('--few', type=int, default=10)
    p.add_argument('--draw', type=int, default=1)
    p.add_argument('--judge', choices=['all', 'others'], default='all')
    p.add_argument('--votes', type=int, default=103)
    p.add_argument('--path', action='store_true', help='note (price, error, loss, nats) while the price rises')
    p.add_argument('--held', action='store_true')
    p.add_argument('--net', choices=['window', 'cnn_bits'], default='cnn_bits')
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--rate', type=float, default=.003)
    p.add_argument('--decay', type=float, default=.3)
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--settings', type=json.loads, help='[[width, rate, decay, steps], ...]')
    a = p.parse_args()
    if a.mode == 'check':
        check()
    else:
        os.makedirs(a.out, exist_ok=True)
        globals()[a.mode](a)
