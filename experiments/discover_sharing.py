"""
Can the descent discover that gates should be shared across positions?

As in shared_scaling.py a circuit looks at a window of the curve at every position and all votes
are added up. But here every position has its own gates and wires. Besides these there is one
common pattern, and at every position a gate either follows the pattern or deviates. Describing a
deviation costs ln(16 * wires^2) nats, what it takes to name a gate type and two wires, and the
objective is loss + description. Nothing else favours sharing, and at the start nothing is shared.

One move for a gate takes the exact effects of its flips at all positions. With F_p[w] the gain at
position p if the pattern becomes w, and O_p the best gain of a change of its own, it picks the w with
the largest  sum over p of max(F_p[w], O_p - price),  and every position takes the better side.

  python discover_sharing.py check
  python discover_sharing.py learn --price 1 [--shuffled]

With the environment variable KEEP_STATE=FOLDER an unfinished run of `learn` is saved every few minutes, and the same
command continues it, with exactly the result of an uninterrupted run (see Kept in images.py). Not with --release.
"""
import argparse
import hashlib
import os
import tempfile
import time

import numpy as np
from numba import get_num_threads, njit

from scaling import Circuit, forward, gate, kind, mnist1d
from shared_scaling import effects, softmax, windows

TABLES = np.array([[t >> i & 1 for t in range(16)] for i in range(4)], np.float32)  # quadrant i + 2 j


@njit(cache=True, fastmath=True)
def quadrants(V, wires, o, q):
    """sum of q over the cases with wire = i and o = j, as columns i + 2 j"""
    C, out = len(q), np.empty((len(wires), 4), np.float32)
    q1, all0, all1 = np.empty(C, np.float32), np.float32(0), np.float32(0)
    for c in range(C):
        q1[c] = q[c] * o[c]
        all0 += q[c]
        all1 += q1[c]
    for s in range(len(wires)):
        v, x, y = V[wires[s]], np.float32(0), np.float32(0)
        for c in range(C):
            m = np.float32(v[c])
            x += q[c] * m
            y += q1[c] * m
        out[s, 3], out[s, 1], out[s, 2], out[s, 0] = y, x - y, all1 - y, all0 - all1 - (x - y)
    return out


@njit(cache=True, fastmath=True)
def refresh(d, at, A, B, T, was, V, votes, S):
    """
    As forward, but computes only gates that changed since the last call or read a signal that did.
    `was` holds the gates that V and S belong to and is brought up to date
    """
    C, last = V.shape[1], at[-2]
    moved, new = np.zeros(at[-1], np.bool_), np.empty(C, np.uint8)
    for k in range(d, at[-1]):
        g = k - d
        if not (moved[A[g]] or moved[B[g]] or was[0, g] != A[g] or was[1, g] != B[g] or was[2, g] != T[g]):
            continue
        was[0, g], was[1, g], was[2, g] = A[g], B[g], T[g]
        gate(T[g], V[A[g]], V[B[g]], new)
        v, some = V[k], np.uint8(0)
        for c in range(C):
            some |= v[c] ^ new[c]
        if some:
            moved[k] = True
            if k >= last:
                s = S[(k - last) // votes]
                for c in range(C):
                    s[c] += 2 * (np.int16(new[c]) - np.int16(v[c]))
            for c in range(C):
                v[c] = new[c]


@njit(cache=True)
def alive(d, at, A, B, T, first, end, live):
    """As liveness, for a circuit of which only the outputs first to end - 1 are used"""
    live[:] = False
    live[first:end] = True
    for k in range(end - 1, d - 1, -1):
        if live[k]:
            q = kind(T[k - d])
            if q & 1:
                live[A[k - d]] = True
            if q & 2:
                live[B[k - d]] = True


def swap(t):
    """The table of a gate if its two inputs change places"""
    return (t & 9) | ((t & 2) << 1) | ((t & 4) >> 1)


class Shared:
    """
    Rows 0 to P - 1 of A, B, T are the positions, row P is the common pattern, and `extra` further rows
    are patterns that a group of positions can share. who[p, g]: the pattern followed (0 the common one), -1 for its own

    With `region` (a number for each position) the last layer has one set of votes for every region, and a
    position uses only the set of its region. So added votes still tell where something was seen.
    V and S hold for a position only the signals that it has: nothing for the votes of other regions (see `own`).
    """

    def __init__(self, d, J, width, depth, P, rng, extra=0, region=None):
        self.c, self.P, self.extra, self.J = Circuit(d, J, width, depth, rng), P, extra, J
        self.region = np.zeros(P, int) if region is None else np.asarray(region)
        if self.region.max():
            self.c.sets(self.region.max() + 1)
        K, below = self.c.K, self.c.below
        self.A, self.B, self.T = (rng.integers(0, below, (P + 1 + extra, K)), rng.integers(0, below, (P + 1 + extra, K)), rng.integers(1, 15, (P + 1 + extra, K)))
        self.who = np.full((P, K), -1)
        self.may = np.ones((P, K), bool)
        self.types = False  # True: a position that often follows an extra pattern pays little to follow it again
        self.word = np.log(16. * below ** 2)  # nats to describe one gate
        self.free = False  # True: only deviations cost, the gates of the pattern do not
        self.V, self.S, self.was = None, None, None

    @property
    def at(self):
        """Start of each layer among the signals that one position has"""
        at = self.c.at.copy()
        if self.region.max():
            at[-1] = at[-2] + self.J * self.c.votes
        return at

    def own(self, w, p, d=0):
        """
        Of w, a value for every gate, those for the gates that position p has: the last layer only with the votes of
        its region. These gates are a circuit too, since nothing reads the last layer. d: w starts with so many inputs
        """
        if not self.region.max():
            return w
        last, n = d + self.c.at[-2] - self.c.d, self.J * self.c.votes
        k = last + self.region[p] * n
        return np.concatenate([w[:last], w[k:k + n]])

    def gates(self, p):
        """Wires and tables of the gates that position p has"""
        return self.own(self.A[p], p), self.own(self.B[p], p), self.own(self.T[p], p)

    def run(self, X):
        """X (inputs, examples, positions). Returns the counts"""
        c, at, E = self.c, self.at, X.shape[1]
        self.V = self.S = None  # frees the old signals before the new ones take as much memory
        V, S = np.zeros((self.P, at[-1], E), np.uint8), np.zeros((self.P, self.J, E), np.int16)
        self.was = np.zeros((self.P, 3, at[-1] - c.d), self.A.dtype)
        for p in range(self.P):
            V[p, :c.d] = X[:, :, p]
            self.was[p] = self.gates(p)
            forward(c.d, at, *self.gates(p), V[p], c.votes, S[p])
        self.V, self.S = V, S
        return self.count(S)

    def count(self, S):
        """The votes S (positions, classes, examples) added up over the positions. Or with all sets of classes"""
        J = self.J
        if len(S[0]) == J:
            return S.sum(0, dtype=np.int64)
        return sum(s[r * J:(r + 1) * J].astype(np.int64) for s, r in zip(S, self.region))

    def look(self, live):
        """Which signals are at work, for every position"""
        c, n = self.c, self.J * self.c.votes
        for p, r in enumerate(self.region):
            alive(c.d, c.at, self.A[p], self.B[p], self.T[p], c.at[-2] + r * n, c.at[-2] + (r + 1) * n, live[p])

    def rerun(self, live):
        c, at = self.c, self.at
        for p in range(self.P):
            refresh(c.d, at, *self.gates(p), self.was[p], self.V[p], c.votes, self.S[p])
        self.look(live)
        return self.count(self.S)

    def membership(self, live):
        """
        Nats for position p to follow extra pattern r (first array) or not to (second array), for gates
        where that pattern is in use. With types the code adapts to the counts over all gates.
        """
        yes, no = np.full((self.extra + 1, self.P), np.log(self.P * max(1, self.extra))), np.zeros((self.extra + 1, self.P))
        if self.types:
            use = live[:, self.c.d:]
            for r in range(1, self.extra + 1):
                f = use & (self.who == r)
                a, n = f.sum(1), (use & f.any(0)).sum(1)
                yes[r], no[r] = -np.log((a + .5) / (n + 1)), -np.log((n - a + .5) / (n + 1))
        return yes, no

    def description(self, live):
        use = live[:, self.c.d:]
        total = (self.word * (use & (self.who < 0)).sum(0)).sum() + (0 if self.free else self.word[(use & (self.who == 0)).any(0)].sum())
        yes, no = self.membership(live)
        for r in range(1, self.extra + 1):
            f = use & (self.who == r)
            total += self.word[f.any(0)].sum() + (yes[r] * f.sum(1) + no[r] * (use & f.any(0) & ~f).sum(1)).sum()
        return float(total)


def judged(m, q, half, g, side, W, O, cand, at_work, held=False):
    """The plan for gate g without a price: choose on one half of the examples, compare on the other (no extra patterns)."""
    P, n = m.P, len(at_work)
    F, own, stay, mine = np.zeros((n, len(cand), 16), np.float32), [], [], []
    now = (lambda t: t) if side == 0 else swap
    test = lambda p, wire, other, table: (quadrants(m.V[p], np.array([wire]), m.V[p][other], q[p] * ~half) @ TABLES)[0, table]
    for i, p in enumerate(at_work):
        V, e = m.V[p], (q[p] * half).astype(np.float32)
        F[i] = quadrants(V, cand, V[O[P, g]], e) @ TABLES
        cand_p = cand.copy()
        cand_p[0] = W[p, g]
        Q = quadrants(V, cand_p, V[O[p, g]], e) @ TABLES
        w = np.unravel_index(Q.argmax(), Q.shape)
        new, old = test(p, cand_p[w[0]], O[p, g], w[1]), test(p, W[p, g], O[p, g], now(m.T[p, g]))
        own.append((cand_p[w[0]], w[1]) if held or new > old else (W[p, g], now(m.T[p, g])))
        mine.append(new if held else max(new, old))
        stay.append(test(p, W[P, g], O[P, g], now(m.T[P, g])))
    mine, stay = np.array(mine), np.array(stay)
    w = np.unravel_index(F.sum(0).argmax(), F.shape[1:])
    new = np.array([test(p, cand[w[0]], O[P, g], w[1]) for p in at_work])
    wire, table, common = (cand[w[0]], w[1], new) if held or new.sum() > stay.sum() else (W[P, g], now(m.T[P, g]), stay)
    return g, side, P, wire, table, at_work, np.where((common >= mine) | ~m.may[at_work, g], 0, -1), own


def learn(m, X, y, rng, steps, pick=4, wires=128, price=1., sharp0=.03, sharp=1., ramp=False, together=False, release=None, pull=None, judge=False, held=0., inputs=None, watch=None, span=(0., 1.), resume=False, single=False, state=None):
    """
    ramp: the price grows in step with how sharply votes count, so that loss and price keep the same unit.
    span: the part of the whole schedule that these steps cover, so that a run can be made of several calls.
    resume: with `together`, keep the gates that split off in an earlier call.
    single: if the changes of a step fail together, try them one after the other instead of half of them.
    m.kept: how many changes each step made.
    state: keeps an unfinished run in a file, to continue after an interruption, see Kept in images.py
    sharp0, sharp: the votes count more and more sharply, from sharp0 to sharp at 80% of the steps. Equal: no schedule.
    release: a control, after this share of the steps every position is on its own, at no price. Before that
    gates split off at the price, or not at all if it is 0.
    pull: the price only counts after this share of the steps. With an earlier release: all positions start
    together, then each goes its own way, then differences that don't pay for themselves are pulled back.
    judge: evidence decides instead of a price. Every step deals the examples into two random halves. The best
    common version and the best version for each position are chosen on one half, and compared on the other.
    held: instead, the last examples (this share) are kept out for good. They only decide between the two versions.
    inputs: share of the candidate wires that come from the inputs, the rest from gates. None: all signals alike.
    m.may[p, g]: whether gate g may split off at position p; another control chooses these places at random.
    """
    full, m.kept = price, []
    assert state is None or release is None  # `release` changes the run for good, which the file does not hold
    if together and not resume:  # start with one circuit for all positions instead of one for each, and let gates split off
        m.who[:] = 0
        m.A[:], m.B[:], m.T[:] = m.A[m.P], m.B[m.P], m.T[m.P]
    first = state.load(m, rng) if state else 0
    c, P, E, n = m.c, m.P, X.shape[1], get_num_threads()
    d, at, K = c.d, m.at, c.K
    live, prob = np.zeros((P, c.at[-1]), bool), np.zeros((m.J, E), np.float32)
    D, moved, queue, shift = np.zeros((n, at[-1], E), np.uint8), np.zeros((n, at[-1]), np.uint8), np.zeros((n, at[-1]), np.int64), np.zeros((n, m.J, E), np.int16)
    slot = np.zeros(K, int)
    fit = E - int(held * E)  # examples that choose the versions
    part = np.zeros((m.J, fit), np.float32)
    m.run(X)

    def draw(below, size):
        if inputs is None:
            return rng.integers(0, below, size)
        from_gates = (rng.random(size) >= inputs) & (np.asarray(below) > d)
        return np.where(from_gates, rng.integers(d, np.maximum(below, d + 1), size), rng.integers(0, d, size))
    for step in range(first, steps):
        if state and step % 10 == 0:
            state.save(step, m, rng)
        f = span[0] + (span[1] - span[0]) * step / steps
        scale = np.float32(sharp0 * (sharp / sharp0) ** min(1., f / .8) / (c.votes * P) ** .5)
        if release is not None:
            m.may[:] = f >= release or (full > 0 and pull is None)
            if f >= release and together:
                together, m.who[:], price = False, -1, 0.
        if pull is not None:
            price = full if f >= pull else 0.
        if ramp:
            price = full * (sharp0 / sharp) ** (1 - min(1., f / .8))
        m.look(live)
        dead = np.flatnonzero(~live[:, d:].any(0))  # free trial structure, half of it shared, half not
        size = (P + 1 + m.extra, len(dead))
        m.A[:, dead], m.B[:, dead], m.T[:, dead] = draw(c.below[dead], size), draw(c.below[dead], size), rng.integers(1, 15, size)
        same = rng.random(len(dead)) < (1 if together else .5 if release is None or (pull is not None and f >= pull) else 0)
        m.who[:, dead] = np.where(same, 0, -1)
        for w in (m.A, m.B, m.T):
            w[:P, dead[same]] = w[P, dead[same]]
        Z = m.rerun(live)
        before = softmax(Z, y, scale, prob)
        if held:
            before = softmax(np.ascontiguousarray(Z[:, :fit]), y[:fit], scale, part)
        before += price * m.description(live)
        used = np.flatnonzero(live[:, d:].any(0))
        gates = rng.choice(used, min(pick, len(used)), replace=False)
        plans, (yes, no) = [], m.membership(live)
        e_at, slot[gates] = np.zeros((P, len(gates), E), np.float32), np.arange(len(gates))
        for p in range(P):
            todo = np.zeros(c.at[-1], bool)
            todo[d + gates] = live[p, d + gates]
            effects(d, at, *m.gates(p), m.V[p], m.own(live[p], p, d), m.own(todo, p, d), c.votes, 1, prob, y, scale, D, moved, queue, shift, e_at[p], m.own(slot, p))
        half = np.arange(E) < fit if held else rng.random(E) < .5 if judge else None
        for g in gates:
            side, r = rng.integers(2), P + rng.integers(1 + m.extra)  # r: the pattern that may change
            W, O = (m.A, m.B) if side == 0 else (m.B, m.A)
            if r > P and not (live[:, d + g] & (m.who[:, g] == r - P)).any():  # unused: start as a copy of the common one
                m.who[m.who[:, g] == r - P, g] = -1  # gates not at work that still followed it keep what they have
                m.A[r, g], m.B[r, g], m.T[r, g] = m.A[P, g], m.B[P, g], m.T[P, g]
            cand = np.concatenate([[W[r, g]], draw(c.below[g], wires)])
            at_work = np.flatnonzero(live[:, d + g])
            if judge:
                plans.append(judged(m, e_at[:, slot[g]], half, g, side, W, O, cand, at_work, held > 0))
                continue
            word = price * m.word[g]
            F, own, alone, other = np.zeros((len(at_work), len(cand), 16), np.float32), [], [], []
            for i, p in enumerate(at_work):
                V, e = m.V[p], e_at[p, slot[g]]
                F[i] = quadrants(V, cand, V[O[r, g]], e) @ TABLES
                cand_p = cand.copy()
                cand_p[0] = W[p, g]
                Q = quadrants(V, cand_p, V[O[p, g]], e) @ TABLES
                w = np.unravel_index(Q.argmax(), Q.shape)
                own.append((cand_p[w[0]], w[1]))
                best, who = Q[w] - word if m.may[p, g] else -np.inf, -1
                for z in range(P, P + 1 + m.extra):  # or follow another pattern as it is
                    if z != r:
                        gain = (e * (m.T[z, g] >> (V[m.A[z, g]] + 2 * V[m.B[z, g]].astype(int)) & 1)).sum() - (price * (yes[z - P, p] - no[z - P, p]) if z > P else 0)
                        if gain >= best:
                            best, who = gain, z - P
                alone.append(best)
                other.append(who)
            alone, other = np.array(alone), np.array(other)
            # the pattern and its use have to be described too
            fixed, each, stay = (0 if m.free else word, np.zeros(len(at_work)), 0) if r == P else (word, price * yes[r - P, at_work], price * no[r - P, at_work])
            value = np.maximum(F - each[:, None, None], (alone - stay)[:, None, None]).sum(0) - fixed
            w = np.unravel_index(value.argmax(), value.shape)
            follow = F[:, w[0], w[1]] - each >= alone - stay if value[w] > alone.sum() else np.zeros(len(at_work), bool)
            plans.append((g, side, r, cand[w[0]], w[1], at_work, np.where(follow, r - P, other), own))
        def change(some):
            """Loss and price with these changes made, and what was there before"""
            old = m.A.copy(), m.B.copy(), m.T.copy(), m.who.copy()
            for g, side, r, wire, table, at_work, who, own in some:
                W, O = (m.A, m.B) if side == 0 else (m.B, m.A)
                W[r, g], m.T[r, g] = wire, table if side == 0 else swap(table)
                m.who[at_work, g] = who  # where the gate is unused it follows what it followed before
                f = np.flatnonzero(m.who[:, g] >= 0)
                m.A[f, g], m.B[f, g], m.T[f, g] = (w[P + m.who[f, g], g] for w in (m.A, m.B, m.T))
                for i in np.flatnonzero(who < 0):
                    p = at_work[i]
                    W[p, g], m.T[p, g] = own[i][0], own[i][1] if side == 0 else swap(own[i][1])
            Z = m.rerun(live)
            return softmax(np.ascontiguousarray(Z[:, :fit]), y[:fit], scale, part) + price * m.description(live), old
        kept, few = 0, plans
        while few:  # all together, then half of them, ...
            now, old = change(few)
            if now <= before + 1e-3:
                kept = len(few)
                break
            m.A[:], m.B[:], m.T[:], m.who[:] = old
            few = few[:len(few) // 2] if not single else []
        if single and not kept:  # together they overshoot: one after the other, each only if it helps
            for plan in plans:
                now, old = change([plan])
                if now <= before + 1e-3:
                    before, kept = now, kept + 1
                else:
                    m.A[:], m.B[:], m.T[:], m.who[:] = old
        m.kept.append(kept)
        if watch:
            watch(step, live)
    m.look(live)
    return live


def shared_part(m, live):
    """Share of the gates at work that follow the common pattern"""
    use = live[:, m.c.d:]
    return 100 * float((use & (m.who == 0)).sum() / use.sum())


def counted(m, live):
    """Gates at work per position (mean), and different gates: versions (wires, table) in use, summed over the gates"""
    use = live[:, m.c.d:]
    rows = [np.stack([w[:m.P, g][use[:, g]] for w in (m.A, m.B, m.T)], 1) for g in np.flatnonzero(use.any(0))]
    return float(use.sum(1).mean()), sum(len(np.unique(r, axis=0)) for r in rows)


def agreement(m, live):
    """
    How often two positions use the same version of a gate that is at work in both, in percent:
    for pairs within the first three or within the last three positions, and for pairs across.
    """
    use, P = live[:, m.c.d:], m.P
    def pairs(ps):
        both = [(use[p] & use[q], (m.who[p] == m.who[q]) & (m.who[p] >= 0)) for p, q in ps]
        return 100 * float(sum((b & s).sum() for b, s in both) / sum(b.sum() for b, _ in both))
    ends = [range(3), range(P - 3, P)]
    return pairs([(p, q) for e in ends for p in e for q in e if p < q]), pairs([(p, q) for p in ends[0] for q in ends[1]])


def sizes(m, live):
    """Added for the comparison: gates in use by place and distinct ones (a gate of the pattern once), and of these the ones that need both inputs"""
    use, out = live[:, m.c.d:], []
    real = np.array([kind(t) == 3 for t in range(16)])[m.T[:m.P]]
    for u in (use, use & real):
        out += [u.sum(), (u & (m.who < 0)).sum() + (u & (m.who == 0)).any(0).sum()]
    return f'gates in use: places {out[0]}, distinct {out[1]}; needing both inputs: places {out[2]}, distinct {out[3]}'


def check_run(rng, extra, types):
    X, y = rng.integers(0, 2, (10, 60, 5)).astype(np.uint8), rng.integers(0, 4, 60)
    m, bad = Shared(10, 4, 20, 4, 5, rng, extra), []
    m.types = types
    def watch(step, live):
        m.rerun(live)  # after a refused step the signals are only refreshed at the next one
        for p in range(5):  # followers equal the pattern, and the stored signals equal a separate evaluation
            f = np.flatnonzero(m.who[p] >= 0)
            z = 5 + m.who[p, f]
            assert (m.A[p, f] == m.A[z, f]).all() and (m.B[p, f] == m.B[z, f]).all() and (m.T[p, f] == m.T[z, f]).all()
            V = list(X[:, :, p].astype(int))
            for a, b, t in zip(m.A[p], m.B[p], m.T[p]):
                V.append(t >> (V[a] + 2 * V[b]) & 1)
            bad.append((np.array(V) != m.V[p]).sum())
    learn(m, X, y, rng, 200, 3, 30, watch=watch)
    assert sum(bad) == 0


def check_kept():
    """A run that is interrupted and continued ends as one that is not"""
    from images import Kept
    class Stop(Exception):
        pass
    r = np.random.default_rng(3)
    X, y = r.integers(0, 2, (10, 60, 5)).astype(np.uint8), r.integers(0, 4, 60)
    with tempfile.TemporaryDirectory() as folder:
        for i, (extra, how) in enumerate(((0, dict(price=.3, together=True, single=True, inputs=.5)), (2, dict(price=1., ramp=True)), (0, dict(price=0., judge=True, together=True)))):
            ends = []
            for cuts in ((), (34, 67)):
                for cut in (*cuts, None):
                    rng, track = np.random.default_rng(5), []
                    m = Shared(10, 4, 20, 4, 5, rng, extra)
                    def watch(step, live):
                        if step == cut:
                            raise Stop
                        track.append(shared_part(m, live))
                    try:
                        live = learn(m, X, y, rng, 100, 3, 20, watch=watch, state=Kept(f'{folder}/{i}', 0., track) if cuts else None, **how)
                    except Stop:
                        continue
                    ends.append((m.A, m.B, m.T, m.who, live, m.kept, track, rng.random()))
            assert len(ends[0][6]) == 100 and all(np.array_equal(u, v) for u, v in zip(*ends))
    print('a run that is interrupted and continued ends exactly like one that is not')


def check():
    rng = np.random.default_rng(0)
    for extra, types in ((0, False), (2, False), (2, True)):
        check_run(rng, extra, types)
    V, o, r = rng.integers(0, 2, (6, 50)).astype(np.uint8), rng.integers(0, 2, 50).astype(np.uint8), rng.normal(size=50).astype(np.float32)
    G = quadrants(V, np.arange(6), o, r) @ TABLES
    for s in range(6):
        for t in range(16):
            assert abs(G[s, t] - (r * (t >> (V[s] + 2 * o.astype(int)) & 1)).sum()) < 1e-4
            out, back = t >> (V[s] + 2 * o.astype(int)) & 1, swap(t) >> (o + 2 * V[s].astype(int)) & 1
            assert (out == back).all()
    print('200 steps: followers always equal the pattern, signals equal a separate evaluation, gains are right')
    check_kept()


def prepare(a):
    """
    The curves as the options say: bits of each window (bits, examples, positions) and classes, to learn and to test.
    With a.pool = N the test curves (a.tests of them) are the same for all a.examples up to N, see scaling.curves.
    All thresholds still come from the examples that are used
    """
    pool, tests = getattr(a, 'pool', 0), getattr(a, 'tests', 2000)
    X, Y, Xt, Yt = mnist1d(a.examples, 8, a.data, pool, tests)
    y, yt = Y.argmax(0), Yt.argmax(0)
    if a.shuffled or a.half_shuffled:
        r = np.random.default_rng(0)
        order = r.permutation(40) if a.shuffled else np.concatenate([np.arange(20), 20 + r.permutation(20)])
        X, Xt = (x.reshape(8, 40, -1)[:, order].reshape(320, -1) for x in (X, Xt))
    if a.half_mirrored:
        for x in (X, Xt):
            x = x.reshape(8, 40, -1)
            x[:, 20:] = 1 - x[::-1, 20:]
    if a.flip:
        noise = np.random.default_rng(1)
        X, Xt = (x ^ (noise.random(x.shape) < a.flip).astype(np.uint8) for x in (X, Xt))
    (W, P), (Wt, _) = windows(X, 8, a.window, a.stride), windows(Xt, 8, a.window, a.stride)
    if a.encoding:
        from input_bits import curves, encode, window_bits
        x, _, xt, _ = curves(a.examples, a.data, pool, tests)
        if a.shuffled or a.half_shuffled:
            x, xt = x[:, order], xt[:, order]
        if a.half_mirrored:
            x[:, 20:], xt[:, 20:] = -x[:, 20:], -xt[:, 20:]
        (W, P), (Wt, _) = (window_bits(b, a.window, a.stride) for b in encode(a.encoding, x, (x, xt)))
    W, Wt = W.reshape(len(W), -1, P), Wt.reshape(len(Wt), -1, P)
    if getattr(a, 'place', False):  # bit t: the window is at position t + 1 or later
        after = (np.arange(P) > np.arange(P - 1)[:, None]).astype(np.uint8)
        W, Wt = (np.concatenate([w, np.broadcast_to(after[:, None], (P - 1, w.shape[1], P))]) for w in (W, Wt))
    return W, y, Wt, yt


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--data', type=int, default=42, help='settings were chosen on 7')
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--pool', type=int, default=0, help='take the examples from so many curves: then the test curves are the same for all --examples')
    p.add_argument('--tests', type=int, default=2000, help='test curves')
    p.add_argument('--window', type=int, default=16)
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--gates', type=int, default=512, help='per position')
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--pick', type=int, default=4)
    p.add_argument('--price', type=float, default=1., help='1: the real length of the description')
    p.add_argument('--pull', type=float, help='the price only counts after this share of the steps')
    p.add_argument('--judge', action='store_true', help='a gate splits off if that helps on examples it was not chosen on; use with --price 0')
    p.add_argument('--held', type=float, default=0., help='as --judge, but on this share of the examples, kept out for good')
    p.add_argument('--keep', type=float, default=0., help='share of the examples that take no part in learning, to choose between runs')
    p.add_argument('--encoding', help='how numbers become bits, see input_bits.py. Scrambling and mirroring then act on the numbers')
    p.add_argument('--inputs', type=float, help='share of the candidate wires that come from the inputs')
    p.add_argument('--ramp', action='store_true', help='raise the price in step with the sharpness of the votes')
    p.add_argument('--sharp0', type=float, default=.03, help='how sharply votes count at the start')
    p.add_argument('--sharp', type=float, default=1., help='and from 80%% of the steps on. Equal to --sharp0: no schedule')
    p.add_argument('--single', action='store_true', help='if the changes of a step fail together, try them one after the other')
    p.add_argument('--release', type=float, help='control: share of the steps after which every position is on its own')
    p.add_argument('--chance', type=float, help='control: gates may split off only at this share of the places, chosen at random')
    p.add_argument('--groups', type=int, default=0, help='extra patterns that a group of positions can share')
    p.add_argument('--types', action='store_true', help='positions learn which extra pattern they usually follow')
    p.add_argument('--half-mirrored', action='store_true', help='turn the second half of the curve upside down: two regions, each alike inside')
    p.add_argument('--flip', type=float, default=0., help='share of input bits flipped at random: harder, but alike at all positions')
    p.add_argument('--place', action='store_true', help='a circuit can also read where its window is, one bit per threshold')
    p.add_argument('--free-pattern', action='store_true', help='charge for deviations only')
    p.add_argument('--together', action='store_true', help='start fully shared and let gates split off')
    p.add_argument('--shuffled', action='store_true')
    p.add_argument('--half-shuffled', action='store_true', help='scramble only the second half of the curve')
    p.add_argument('--seeds', type=int, nargs='*', default=[1])
    a = p.parse_args()
    if a.mode == 'check':
        check()
    else:
        W, y, Wt, yt = prepare(a)
        P = W.shape[2]
        k = len(y) - int(a.keep * len(y))  # the examples after k take no part in learning
        W, y, Wv, yv = np.ascontiguousarray(W[:, :k]), y[:k], np.ascontiguousarray(W[:, k:]), y[k:]
        for seed in a.seeds:
            rng, start, track, state = np.random.default_rng(seed), time.perf_counter(), [], None
            if os.environ.get('KEEP_STATE') and a.release is None:
                from images import Kept
                name = hashlib.sha256(repr((sorted((k, v) for k, v in vars(a).items() if k != 'seeds'), seed)).encode()).hexdigest()[:16]
                os.makedirs(os.environ['KEEP_STATE'], exist_ok=True)
                state = Kept(os.path.join(os.environ['KEEP_STATE'], name), also=track)
            m = Shared(len(W), 10, a.gates // a.depth, a.depth, P, rng, a.groups)
            m.free, m.types = a.free_pattern, a.types
            if a.chance is not None:
                m.may[:] = np.random.default_rng(1000 + seed).random(m.may.shape) < a.chance
            live = learn(m, W, y, rng, a.steps, a.pick, price=a.price, sharp0=a.sharp0, sharp=a.sharp, ramp=a.ramp, together=a.together, release=a.release, pull=a.pull, judge=a.judge or a.held > 0, held=a.held, inputs=a.inputs, single=a.single, watch=lambda s, live: track.append(shared_part(m, live)) if s % max(1, a.steps // 8) == 0 else None, state=state)
            if state:  # count the seconds before an interruption as well
                start = time.perf_counter() - state.seconds()
            train, test = (100 * float((m.run(x).argmax(0) != z).mean()) for x, z in ((W, y), (Wt, yt)))
            kept = 100 * float((m.run(Wv).argmax(0) != yv).mean()) if a.keep else 0
            loss = softmax(m.run(W), y, np.float32(1 / (m.c.votes * P) ** .5), np.zeros((10, len(y)), np.float32))
            each = [100 * float((live[p, m.c.d:] & (m.who[p] == 0)).sum() / live[p, m.c.d:].sum()) for p in range(P)]
            group = [100 * float((live[p, m.c.d:] & (m.who[p] > 0)).sum() / live[p, m.c.d:].sum()) for p in range(P)]
            print(f'{"half mirrored" if a.half_mirrored else "shuffled" if a.shuffled else "half shuffled" if a.half_shuffled else "in order"}{f", {100 * a.flip:g}% of bits flipped" if a.flip else ""}{f", {a.encoding}" if a.encoding else ""}{", place as input" if a.place else ""} | price {a.price:g}{' ramp' if a.ramp else ''}{f', sharpness {a.sharp0:g} to {a.sharp:g}' if (a.sharp0, a.sharp) != (.03, 1.) else ''}{', one by one' if a.single else ''}{', pattern free' if a.free_pattern else ''}{', starts together' if a.together else ''}{', types' if a.types else ''}{f', all released at {a.release:g}' if a.release is not None else ''}{f', price from {a.pull:g}' if a.pull is not None else ''}{f', judged on {a.held:g} held out' if a.held else ', judged on other examples' if a.judge else ''}{f', splits at a random {a.chance:g}' if a.chance is not None else ''} | seed {seed} | wrong: train {train:5.1f}%{f' kept out {kept:5.1f}%' if a.keep else ''} test {test:5.1f}% | shared {shared_part(m, live):.0f}% of gates (over time {" ".join(f"{t:.0f}" for t in track)}; per position {" ".join(f"{t:.0f}" for t in each)}{"; in an extra pattern " + " ".join(f"{t:.0f}" for t in group) if a.groups else ""}; same version within ends {agreement(m, live)[0]:.0f}, across {agreement(m, live)[1]:.0f}) | description {m.description(live):.0f} nats + loss {loss:.0f}, by chance {len(y) * np.log(10):.0f}, objective {a.price * m.description(live) + loss:.0f} | steps without a change {' '.join(f'{100 * np.mean(np.array(k) == 0):.0f}' for k in np.array_split(m.kept, 5))}% | {sizes(m, live)} | {time.perf_counter() - start:.0f} s', flush=True)
            if state:
                state.done()
