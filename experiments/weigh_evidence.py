"""
One rule that finds how much positions should share: each position weighs the evidence of all others.

All positions start with the same circuit. When a gate is reconsidered at position p, every candidate (wire, table)
gets the gain it has at p and the gains the same change would have at every other position q, each measured by exact
flips. Position p takes the candidate with the largest  sum over q of w[p, q] * gain_q.  Equal weights keep all
positions identical, which is a circuit shared by all. A weight only on itself is a circuit of its own.

One decision for the whole run sets the weights. Until --begin there is one circuit for all, so the positions can be
compared, and a few examples (--held) take no part in learning. At every step each way of weighing says what it would
choose at each position, and what that is worth on the examples kept out is added up. The ways are: equal weights,
some extra weight of a position on itself, only itself, and a regression without negative weights of the gains at p on
the examples kept out on the gains of all positions on the others, which finds groups of positions that are alike.
At --begin the way that was worth most is taken, or one circuit if that was worth --loyal of it. Then all examples
take part. All this is a by-product of the steps of the shared circuit: nothing is branched and no run is chosen
afterwards.

With --groups the ways are: one circuit for all, a few groups of positions with one circuit each, and a circuit for
each position. The groups come from how well the gains at one position, on the examples that learn, agree with the
gains at another on the examples kept out. If the evidence of all positions together is worth more than that of each
position alone, there is one circuit to the end. Otherwise the fewest groups are taken that bring --enough of what
separate circuits bring beyond a common one, and if none does, separate circuits.

  python weigh_evidence.py check
  python weigh_evidence.py learn --half-mirrored
  python weigh_evidence.py learn --half-mirrored --groups --window 8 --stride 1 --sharp0 1.4 --sharp 1.4 --begin 0.3
  ... --explain 0.25 --enough 0.75    a decision meant not to depend on the size of the circuit. It does: it failed at 1408 gates
  ... --explain 0.25 --enough 0.75 --rival one    the repaired decision
  ... --explain 0.25 --enough 0.75 --rival one --regroup 1.25    groups can still split, and positions move, after the decision
"""
import argparse
import os
import time

import numpy as np
from numba import get_num_threads, njit
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import nnls

from discover_sharing import TABLES, counted, prepare, swap
from scaling import Circuit, forward, liveness
from shared_scaling import effects, softmax
from structure_descent import gate

SELF = 0., .05, .1, .2, .4, 1.  # extra weight of a position on itself
GROUPS = 2, 3, 4  # numbers of groups to consider
SWAP = np.array([swap(t) for t in range(16)])


@njit(cache=True, fastmath=True)
def refresh(d, at, A, B, T, V, votes, S, changed):
    """Brings the signals and counts of one circuit up to date after some gates changed (True in `changed`, which is reset)"""
    last, new = at[-2], np.empty(V.shape[1], np.uint8)
    moved = np.zeros(len(V), np.bool_)
    for k in range(d, len(V)):
        g = k - d
        if changed[g] or moved[A[g]] or moved[B[g]]:
            changed[g] = False
            gate(T[g], V[A[g]], V[B[g]], new)
            v, some = V[k], np.uint8(0)
            for c in range(len(new)):
                some |= new[c] ^ v[c]
            if some:
                moved[k] = True
                if k >= last:
                    j = (k - last) // votes
                    for c in range(len(new)):
                        S[j, c] += 2 * (np.int16(new[c]) - np.int16(v[c]))
                v[:] = new


class Positions:
    """A circuit for every position: rows of A, B, T"""

    def __init__(self, d, J, width, depth, P, rng):
        self.c, self.P = Circuit(d, J, width, depth, rng), P
        self.A, self.B, self.T = (np.tile(w, (P, 1)) for w in (self.c.A, self.c.B, self.c.T))
        self.V, self.S = None, None

    def run(self, X):
        """X (inputs, examples, positions). Returns the counts"""
        c = self.c
        self.V, self.S = np.zeros((self.P, c.at[-1], X.shape[1]), np.uint8), np.zeros((self.P, c.J, X.shape[1]), np.int16)
        for p in range(self.P):
            self.V[p, :c.d] = X[:, :, p]
        return self.rerun()

    def rerun(self):
        c = self.c
        for p in range(self.P):
            forward(c.d, c.at, self.A[p], self.B[p], self.T[p], self.V[p], c.votes, self.S[p])
        return self.S.sum(0, dtype=np.int64)

    def update(self, changed):
        """The same if only the gates marked in `changed` (positions, gates) are new. Resets the marks"""
        c = self.c
        for p in np.flatnonzero(changed.any(1)):
            refresh(c.d, c.at, self.A[p], self.B[p], self.T[p], self.V[p], c.votes, self.S[p], changed[p])
        return self.S.sum(0, dtype=np.int64)


def gains(V, cand, others, e, parts):
    """
    Gain of every other wire, candidate and table at one position, for each part of the examples:
    (parts, others, candidates, 16). e: loss with output 0 minus loss with output 1
    """
    U, out = len(others), np.empty((len(parts), len(others), len(cand), 4), np.float32)
    for i, part in enumerate(parts):
        q = e[part]
        R = np.empty((len(q), U + 1), np.float32)
        R[:, 0] = q
        R[:, 1:] = (V[others, part] * q).T
        G, total = V[cand, part].astype(np.float32) @ R, R.sum(0)
        x, y = G[:, :1].T, G[:, 1:].T
        out[i, :, :, 3], out[i, :, :, 1], out[i, :, :, 2] = y, x - y, total[1:, None] - y
        out[i, :, :, 0] = total[0] - total[1:, None] - (x - y)
    return out @ TABLES


def regress(M, b, ridge):
    """Weights w >= 0 for the best forecast. ridge pulls towards the best equal weights"""
    P, W = len(b), np.zeros_like(b)
    for p in range(P):
        size = np.trace(M[p]) / P
        if size <= 0:
            W[p] = 1
            continue
        equal = max(0., b[p].sum() / M[p].sum())
        L = np.linalg.cholesky(M[p] + (ridge + 1e-6) * size * np.eye(P))
        W[p] = nnls(L.T, np.linalg.solve(L, b[p] + ridge * size * equal))[0]
        if W[p].sum() <= 0:
            W[p] = 1
        W[p] /= W[p].sum()
    return W


def agree(b):
    """Correlation of the gains at any two positions, free of the noise of the examples: both sides saw different ones"""
    size = np.sqrt(np.maximum(np.diag(b), 1e-9 + 1e-3 * np.abs(b).max()))
    return np.clip((b + b.T) / 2 / np.outer(size, size), -1, 1)


def group(b, counts):
    """Weights for each number of groups: equal within the group, none outside"""
    C, P = agree(b), len(b)
    tree = linkage((1 - C)[np.triu_indices(P, 1)], 'average')
    out = []
    for k in counts:
        name = fcluster(tree, k, 'maxclust')
        same = name[:, None] == name
        out.append(same / same.sum(1, keepdims=True))
    return out


def decide(worth, enough):
    """Which way to take, given what they are worth: one circuit, 2, 3, ... groups, separate circuits"""
    if worth[0] >= worth[-1]:
        return 0
    return int((worth >= worth[0] + enough * (worth[-1] - worth[0])).argmax())


def explained(b, same):
    """Share of the disagreement between positions that lies between groups, not within. same: weights as from `group`"""
    D, off = 1 - agree(b), ~np.eye(len(b), dtype=bool)
    within = (same > 0) & off
    return float(1 - D[within].mean() / max(1e-9, D[off].mean())) if within.any() else 1.


def decide_by_groups(worth, part, explain, enough, rival='best'):
    """
    The same, but separate circuits are compared with nothing: what they are worth depends on the size of the circuit.
    part: what groups explain of the disagreement between positions. Below `explain` there are no groups, so separate
    circuits. If groups are worth more than separate circuits, positions gain from more evidence, not from being
    different: one circuit. Otherwise the fewest groups that bring `enough` of what the best groups bring
    rival='one': one circuit only if that itself is worth at least as much as separate circuits, as in `decide`. Real
    groups can also be worth more than separate circuits. If no groups are worth more than one circuit, separate circuits
    """
    one, some, alone = worth[0], worth[1:-1], worth[-1]
    if part < explain:
        return len(worth) - 1
    if rival == 'one':
        if one >= alone:
            return 0
        if one >= some.max():
            return len(worth) - 1
    elif max(one, some.max()) >= alone or one >= some.max():
        return 0
    return 1 + int((some >= one + enough * (some.max() - one)).argmax())


class Regroup:
    """
    Groups that can still change after the decision.
    Split: positions of one group share a circuit, so their gains can be compared as before the decision. Choices made
    with the gains on one half of the examples are judged by the gains on the other half. If choosing for each half of
    a group on its own is worth `more` times what choosing for the whole group is worth, the group splits, although
    each part then has less evidence. When little is left to learn both are small, so the difference must also be that
    large compared to the most the whole group was worth since it last changed.
    Move: a position takes the circuit of another group if that lowers the loss.
    """

    def __init__(self, W, more, memory):
        self.name, self.more, self.memory = np.unique(W, axis=0, return_inverse=True)[1].ravel(), more, memory
        P = len(W)
        self.b, self.whole, self.parts, self.most, self.age, self.log = np.zeros((P, P)), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P, int), []
        self.U = self.weights()  # the best split of each group so far

    def weights(self):
        same = self.name[:, None] == self.name
        return same / same.sum(1, keepdims=True)

    def step(self):
        for x in (self.b, self.whole, self.parts):
            x *= np.exp(-1 / self.memory)
        self.age += 1

    def see(self, p, w, one, two, here):
        """one, two: gains of all positions (positions, changes) on each half of the examples, w: weights of p, here: its present choice"""
        for G, H in ((one, two[p]), (two, one[p])):
            mine = np.flatnonzero(w > 0)
            H, G = H - H[here], G[mine]
            self.b[p, mine] += G @ H
            self.whole[p] += H[(w[mine].astype(np.float32) @ G).argmax()]
            self.parts[p] += H[(self.U[p, mine].astype(np.float32) @ G).argmax()]

    def propose(self):
        self.U = self.weights()
        for k in np.unique(self.name):
            i = np.flatnonzero(self.name == k)
            if len(i) > 2 and np.abs(self.b[np.ix_(i, i)]).max() > 0:
                self.U[np.ix_(i, i)] = group(self.b[np.ix_(i, i)], [2])[0]

    def forget(self, i):
        self.b[i], self.b[:, i], self.whole[i], self.parts[i], self.most[i], self.age[i] = 0, 0, 0, 0, 0, 0

    def split(self, step):
        """Splits every group where that is worth it. Returns whether any did"""
        done = False
        for k in np.unique(self.name):
            i = np.flatnonzero(self.name == k)
            whole, parts = self.whole[i].sum(), self.parts[i].sum()
            self.most[i] = max(self.most[i].max(), whole)
            if self.age[i].min() >= self.memory and parts - whole > (self.more - 1) * self.most[i[0]] and (self.U[i[0], i] == 0).any():
                away = i[self.U[i[0], i] == 0]
                self.name[away] = self.name.max() + 1
                self.log.append(f'{step} split {i[0]}-{i[-1]} at {away[0]}-{away[-1]} ({len(i) - len(away)}+{len(away)}) {1 + (parts - whole) / max(self.most[i[0]], 1e-9):.2f}')
                self.forget(i)
                done = True
        if done:
            self.U = self.weights()
        return done

    def move(self, m, y, scale, step):
        """Every position in turn takes the circuit of the group that gives the lowest loss. Returns whether any changed"""
        c, done = m.c, False
        prob, S = np.empty((c.J, len(y)), np.float32), np.zeros_like(m.S[0])
        Z = m.S.sum(0, dtype=np.int64)
        now = softmax(Z, y, scale, prob)
        for p in range(m.P):
            best = now - 1e-3, None
            V = m.V[p].copy()
            for k in np.unique(self.name):
                q = np.flatnonzero(self.name == k)[0]
                if k != self.name[p]:
                    forward(c.d, c.at, m.A[q], m.B[q], m.T[q], V, c.votes, S)
                    loss = softmax(Z - m.S[p] + S, y, scale, prob)
                    if loss < best[0]:
                        best = loss, q
            if best[1] is not None:
                q = best[1]
                self.log.append(f'{step} moved {p} to {q} {now:.0f}>{best[0]:.0f}')
                Z -= m.S[p]
                m.A[p], m.B[p], m.T[p] = m.A[q], m.B[q], m.T[q]
                forward(c.d, c.at, m.A[p], m.B[p], m.T[p], m.V[p], c.votes, m.S[p])
                Z += m.S[p]
                now, self.name[p], done = best[0], self.name[q], True
                self.forget(p)
        if done:
            self.U = self.weights()
        return done


def learn(m, X, y, rng, steps, pick=8, wires=128, sharp0=.03, sharp=1., inputs=.5, held=.1, begin=.7, memory=500, ridge=.1, loyal=.33, own=None, blind=False, groups=False, enough=.6, stay=False, explain=None, rival='best', regroup=None, watch=None):
    """
    begin: before this share of the steps the evidence counts equally, so there is one circuit. Then the decision is
    made, and the examples kept out take part too.
    memory: steps after which old evidence counts 1/e. ridge: pull of the regression towards equal weights.
    loyal: stay with one circuit if that is worth at least this share of the best way.
    groups: the ways are one circuit, groups of positions, and a circuit for each, see `decide` (which uses `enough`
    in place of `loyal`).
    explain: with groups, decide by `decide_by_groups` instead. rival: see there.
    regroup: if groups were chosen they can still change, see `Regroup`. A group splits if that is worth this many times as much.
    Controls: stay always keeps one circuit, all else as in the rule. own is a fixed weight of a position on itself, with no examples kept out. blind always takes the regression
    """
    c, P, E = m.c, m.P, X.shape[1]
    d, at, K, J = c.d, c.at, c.K, c.J
    n = 0 if own is not None else int(held * E)
    keep, out, everyone = slice(0, E - n), slice(E - n, E), slice(0, E)
    live, prob = np.zeros((P, at[-1]), bool), np.zeros((J, E), np.float32)
    threads = get_num_threads()
    D, moved, queue, shift = np.zeros((threads, at[-1], E), np.uint8), np.zeros((threads, at[-1]), np.uint8), np.zeros((threads, at[-1]), np.int64), np.zeros((threads, J, E), np.int16)
    q = np.zeros((P, K, E), np.float32)
    M, b, W = np.zeros((P, P, P)), np.zeros((P, P)), np.full((P, P), 1. / P)
    R = W.copy()  # the regression so far
    counts = [k for k in GROUPS if k < P]
    first = [np.full((P, P), 1. / P)] * (1 + len(counts)) + [np.eye(P)]
    ways = first if groups else [(1 - z) / P + z * np.eye(P) for z in SELF]  # from fully shared to separate
    worth, picked = np.zeros(len(ways) + 1), None  # gain on the examples kept out if a way made the choices; last: the regression

    def draw(below, size):
        gate = (rng.random(size) >= inputs) & (np.asarray(below) > d)
        return np.where(gate, rng.integers(d, np.maximum(below, d + 1), size), rng.integers(0, d, size))
    m.run(X)
    new = np.zeros((P, K), bool)
    m.regroup = None
    halves = slice(0, E // 2), slice(E // 2, E)
    for step in range(steps):
        f = step / steps
        scale = np.float32(sharp0 * (sharp / sharp0) ** min(1., f / .8) / (c.votes * P) ** .5)
        asking = n and f < begin
        used = keep if asking else everyone
        if asking and step % 10 == 0:
            R = regress(M, b, ridge)
            if groups and step:
                ways = ways[:1] + group(b, counts) + ways[-1:]
        if f >= begin and picked is None:
            if own is not None:
                picked, W = -1, np.where(np.eye(P) > 0, own, (1 - own) / (P - 1))
            elif groups and explain is not None and not stay:
                ways = ways[:1] + group(b, counts) + ways[-1:]
                m.part = explained(b, ways[1 + counts.index(3)])  # three groups; also for the output
                picked = decide_by_groups(worth[:-1], m.part, explain, enough, rival)
                W = ways[picked]
            else:
                picked = len(ways) if blind else 0 if stay else decide(worth[:-1], enough) if groups else 0 if worth[0] >= loyal * worth.max() else int(worth.argmax())
                W = (ways + [R])[picked]
            if regroup is not None and groups and own is None and 0 < picked < len(ways) - 1:
                m.regroup = Regroup(W, regroup, memory)
        for p in range(P):
            liveness(d, at, m.A[p], m.B[p], m.T[p], live[p])
        late = m.regroup
        if late:
            late.step()
            if step % 10 == 0:
                changed = late.split(step)
                if step % 100 == 0 and late.move(m, y, scale, step):
                    changed = True
                    for p in range(P):
                        liveness(d, at, m.A[p], m.B[p], m.T[p], live[p])
                if changed:
                    W = late.weights()
                else:
                    late.propose()
        dead = np.flatnonzero(~live[:, d:].any(0))  # free trial structure, the same at all positions
        m.A[:, dead], m.B[:, dead], m.T[:, dead] = draw(c.below[dead], len(dead)), draw(c.below[dead], len(dead)), rng.integers(1, 15, len(dead))
        new[:, dead] = True
        Z = m.update(new)
        softmax(Z, y, scale, prob)
        value = lambda Z: softmax(np.ascontiguousarray(Z[:, used]), y[used], scale, np.empty((J, len(y[used])), np.float32))
        before = value(Z)
        names = np.flatnonzero(live[:, d:].any(0))
        gates = rng.choice(names, min(pick, len(names)), replace=False)
        for p in range(P):
            todo = np.zeros(at[-1], bool)
            todo[d + gates] = live[p, d + gates]
            q[p, gates] = 0
            effects(d, at, m.A[p], m.B[p], m.T[p], m.V[p], live[p], todo, c.votes, 1, prob, y, scale, D, moved, queue, shift, q[p])
        plans = []
        M *= np.exp(-1 / memory)
        b *= np.exp(-1 / memory)
        if asking:
            worth *= np.exp(-1 / memory)
        for g in gates:
            side = rng.integers(2)
            A, B = (m.A, m.B) if side == 0 else (m.B, m.A)
            now = m.T[:, g] if side == 0 else SWAP[m.T[:, g]]
            present, at_wire = np.unique(A[:, g], return_inverse=True)
            others, at_other = np.unique(B[:, g], return_inverse=True)
            cand = np.concatenate([present, draw(c.below[g], wires)])
            parts = (keep, out) if asking else halves if late else (everyone,)
            F = np.zeros((P, len(parts), len(others), len(cand), 16), np.float32)
            for z in np.flatnonzero(live[:, d + g]):
                F[z] = gains(m.V[z], cand, others, q[z, g], parts)
            done = {}  # positions with the same version of the gate and the same weights need one computation
            for p in np.flatnonzero(live[:, d + g]):
                key = at_other[p], at_wire[p], now[p]
                if key not in done:
                    G = (F[:, :, at_other[p]].sum(1) if late else F[:, 0, at_other[p]]).reshape(P, -1)
                    G = G - G[:, at_wire[p] * 16 + now[p]][:, None]
                    done[key] = G, (G.astype(np.float64) @ G.T if asking else None)
                G, square = done[key]
                if asking:
                    H = F[p, 1, at_other[p]].ravel()
                    M[p] += square
                    H = H - H[at_wire[p] * 16 + now[p]]
                    b[p] += G @ H
                    worth += H[(np.array([w[p] for w in ways] + [R[p]], np.float32) @ G).argmax(1)]
                if late:
                    late.see(p, W[p], F[:, 0, at_other[p]].reshape(P, -1), F[:, 1, at_other[p]].reshape(P, -1), at_wire[p] * 16 + now[p])
                best = int((W[p].astype(np.float32) @ G).argmax())
                if best != at_wire[p] * 16 + now[p]:
                    plans.append((p, g, side, cand[best // 16], best % 16))
        rows = [r for r in gates if any(x[1] == r for x in plans)]
        tries = [rows] if rows else []  # all together, and if that fails one gate after the other
        while tries:
            rows = tries.pop(0)
            old = m.A[:, rows], m.B[:, rows], m.T[:, rows]
            for p, g, side, wire, table in plans:
                if g in rows:
                    new[p, g] = True
                    (m.A if side == 0 else m.B)[p, g] = wire
                    m.T[p, g] = table if side == 0 else SWAP[table]
            some = new.copy()
            after = value(m.update(new))
            if after <= before + 1e-3:
                before = after
                continue
            m.A[:, rows], m.B[:, rows], m.T[:, rows] = old
            m.update(some)
            if len(rows) > 1:
                tries = [[g] for g in rows]
        if watch:
            watch(step, W, live, R, worth, ways)
    return live, W, picked


def alike(m, live):
    """Share of the pairs of positions that have the same version of a gate, among gates at work in both, in percent"""
    use, d = live[:, m.c.d:], m.c.d
    same = both = 0
    for p in range(m.P):
        for r in range(p):
            u = use[p] & use[r]
            both += u.sum()
            same += (u & (m.A[p] == m.A[r]) & (m.B[p] == m.B[r]) & (m.T[p] == m.T[r])).sum()
    return 100 * float(same / max(1, both))


def check():
    rng = np.random.default_rng(0)
    V, e = rng.integers(0, 2, (9, 50)).astype(np.uint8), rng.normal(size=50).astype(np.float32)
    F = gains(V, np.arange(5), np.array([6, 8]), e, (slice(0, 30), slice(30, 50)))
    for i, part in enumerate((np.arange(30), np.arange(30, 50))):
        for o, w in enumerate((6, 8)):
            for s in range(5):
                for t in range(16):
                    assert abs(F[i, o, s, t] - (e[part] * (t >> (V[s, part] + 2 * V[w, part].astype(int)) & 1)).sum()) < 1e-4
    X, y = rng.integers(0, 2, (10, 80, 5)).astype(np.uint8), rng.integers(0, 4, 80)
    for own, groups in ((.2, False), (None, False), (None, True), (1., False)):  # equal weights must keep one circuit for all
        m = Positions(10, 4, 20, 4, 5, rng)
        live, W, picked = learn(m, X, y, rng, 150, 3, 30, own=own, begin=.1 if own else .5, groups=groups)
        if own == .2:
            assert (m.A == m.A[0]).all() and (m.B == m.B[0]).all() and (m.T == m.T[0]).all()
        if groups:  # and positions in one group keep one circuit
            for p, r in zip(*np.nonzero((W[:, None] == W).all(2))):
                assert (m.A[p] == m.A[r]).all() and (m.T[p] == m.T[r]).all()
        for p in range(5):
            Z = list(X[:, :, p].astype(int))
            for a, b, t in zip(m.A[p], m.B[p], m.T[p]):
                Z.append(t >> (Z[a] + 2 * Z[b]) & 1)
            assert (np.array(Z) == m.V[p]).all()  # kept up to date step by step
        S = m.S.copy()
        m.rerun()
        assert (S == m.S).all()
        assert (W >= 0).all() and np.allclose(W.sum(1), 1)
    G = rng.normal(size=(5, 4000))  # the regression finds hidden weights
    assert [decide(np.array(w), .6) for w in ([5, 9, 9, 4], [1, 3, 8, 10], [1, 2, 3, 10])] == [0, 2, 3]
    for w, part, way in (([5, 9, 9, 4], .5, 0), ([1, 8, 9, 10], .1, 3), ([1, 3, 8, 10], .5, 2), ([4, 7, 8, 20], .5, 1), ([4, 8, 9, 8], .5, 0)):
        assert decide_by_groups(np.array(w), part, .25, .75) == way
    for w, part, way in (([5, 9, 9, 4], .5, 0), ([1, 8, 9, 10], .1, 3), ([30, 51, 80, 88, 86], .6, 2), ([4, 4, 4, 9], .5, 3), ([4, 4, 4, 4], .5, 0)):
        assert decide_by_groups(np.array(w), part, .25, .75, 'one') == way
    b = np.array([1, 1, 0, 0, 1])[:, None] == np.array([1, 1, 0, 0, 1])  # and the groups
    assert ((group(b * 3. + rng.normal(size=(5, 5)) * .3, [2])[0] > 0) == b).all()
    assert explained(b * 1., group(b * 1., [2])[0]) > .99 and explained(np.eye(6) + .5, group(np.eye(6) + .5, [2])[0]) < .01
    hidden = np.array([.5, .3, 0, .2, 0])
    W = regress((G @ G.T)[None].repeat(5, 0), (G @ (hidden @ G + rng.normal(size=4000)))[None].repeat(5, 0), 0.)
    assert np.abs(W - hidden).max() < .05
    for alike_ones in (False, True):  # a group splits where its halves differ, and only then
        late = Regroup(np.full((6, 6), 1 / 6), 1.25, 50)
        for step in range(200):
            G = rng.normal(size=(2, 1, 60)).repeat(3, 1).reshape(6, 60) if not alike_ones else rng.normal(size=(1, 60)).repeat(6, 0)
            one, two = (G + .3 * rng.normal(size=G.shape) for _ in range(2))
            late.step()
            for p in range(6):
                late.see(p, late.weights()[p], one, two, 0)
            if step % 10 == 0 and not late.split(step):
                late.propose()
        assert (late.name[:, None] == late.name).tolist() == (np.eye(1 if alike_ones else 2).repeat(6 if alike_ones else 3, 0).repeat(6 if alike_ones else 3, 1) > 0).tolist()
    loss = lambda m: softmax(m.S.sum(0, dtype=np.int64), y, np.float32(.3), np.empty((4, 80), np.float32))
    m, moved = Positions(10, 4, 20, 4, 5, rng), 0
    for _ in range(20):
        m.T[:3], m.T[3:] = rng.integers(0, 16, m.T.shape[1]), rng.integers(0, 16, m.T.shape[1])
        m.run(X)
        late, before = Regroup(np.array([[1, 1, 1, 0, 0]] * 3 + [[0, 0, 0, 1, 1]] * 2) / 3, 1., 50), loss(m)
        done, S = late.move(m, y, np.float32(.3), 0), m.S.copy()
        moved += done
        m.rerun()
        assert (S == m.S).all() and (loss(m) < before if done else loss(m) == before)
        for p, r in zip(*np.nonzero(late.weights())):
            assert (m.A[p] == m.A[r]).all() and (m.B[p] == m.B[r]).all() and (m.T[p] == m.T[r]).all()
    assert moved
    print('gains are right, equal weights keep one circuit, signals equal a separate evaluation, the regression finds hidden weights')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--data', type=int, default=7, help='settings were chosen on 7')
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--window', type=int, default=16)
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--gates', type=int, default=2048, help='per position')
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--pick', type=int, default=8)
    p.add_argument('--encoding', default='levels:16+slope:16:1,2,3+compare:16:2,3,4')
    p.add_argument('--inputs', type=float, default=.5)
    p.add_argument('--sharp0', type=float, default=.03, help='how sharply votes count at the start')
    p.add_argument('--sharp', type=float, default=1., help='and from 80%% of the steps on. Equal to --sharp0: no schedule')
    p.add_argument('--groups', action='store_true', help='choose between one circuit, groups of positions and a circuit for each')
    p.add_argument('--enough', type=float, default=.6, help='with --groups: share of the gain of separate circuits that groups must bring')
    p.add_argument('--explain', type=float, help='with --groups: the decision that does not depend on size, with separate circuits if three groups explain less than this share of the disagreement between positions. --enough is then the share of the gain of the best groups')
    p.add_argument('--rival', choices=['best', 'one'], default='best', help='with --explain: one circuit if the best of one circuit and groups (best) or only if one circuit itself (one) is worth at least as much as separate circuits')
    p.add_argument('--regroup', type=float, help='with --groups: after the decision a group can split, if that is worth this many times as much as the whole group, and positions can move to another group')
    p.add_argument('--stay', action='store_true', help='control: the same, but always stay with one circuit')
    p.add_argument('--held', type=float, default=.1, help='share of the examples kept out to learn the weights')
    p.add_argument('--begin', type=float, default=.7, help='share of the steps with one circuit, then the decision')
    p.add_argument('--memory', type=float, default=500.)
    p.add_argument('--ridge', type=float, default=.1)
    p.add_argument('--blind', action='store_true', help='control: always take the regression')
    p.add_argument('--loyal', type=float, default=.33, help='stay with one circuit if that is worth this share of the best way')
    p.add_argument('--own', type=float, help='control: fixed weight of a position on itself')
    p.add_argument('--half-mirrored', action='store_true')
    p.add_argument('--verbose', action='store_true', help='also print the groups that were considered over time')
    p.add_argument('--place', action='store_true', help='a circuit can also read where its window is, one bit per threshold')
    p.add_argument('--save', help='folder for the circuit and for what each way of weighing was worth at every step')
    p.add_argument('--shuffled', action='store_true')
    p.add_argument('--seeds', type=int, nargs='*', default=[1])
    a = p.parse_args()
    if a.mode == 'check':
        check()
    else:
        a.half_shuffled, a.flip = False, 0.
        X, y, Xt, yt = prepare(a)
        X, P = np.ascontiguousarray(X), X.shape[2]
        for seed in a.seeds:
            rng, start, track = np.random.default_rng(seed), time.perf_counter(), []
            worths = []  # after every step until the decision

            def watch(step, W, live, R, worth, ways):
                if step < a.begin * a.steps:
                    worths.append(worth.copy())
                if step % max(1, a.steps // 10) == a.steps // 10 - 1:
                    ends = R[:4, :4].sum(1).mean() + R[-4:, -4:].sum(1).mean()
                    track.append(f'{100 * np.diag(R).mean():.0f}/{50 * ends:.0f}/{alike(m, live):.0f}[' + ' '.join(f'{x:.0f}' for x in 100 * worth / max(1e-9, np.abs(worth).max())) + ']')
                    if a.verbose and a.groups and step < a.begin * a.steps:
                        print(step + 1, *(''.join(chr(97 + i) for i in np.unique(w, axis=0, return_inverse=True)[1].ravel()) for w in ways[1:-1]))
            m = Positions(len(X), 10, a.gates // a.depth, a.depth, P, rng)
            live, W, picked = learn(m, X, y, rng, a.steps, a.pick, sharp0=a.sharp0, sharp=a.sharp, inputs=a.inputs, held=a.held, begin=a.begin, memory=a.memory, ridge=a.ridge, loyal=a.loyal, own=a.own, blind=a.blind, groups=a.groups, enough=a.enough, stay=a.stay, explain=a.explain, rival=a.rival, regroup=a.regroup, watch=watch)
            chosen = '' if a.own is not None else f', decided {([1, *(k for k in GROUPS if k < P), P, "regression"] if a.groups else [*SELF, "regression"])[picked]}{" circuits" if a.groups else ""}'
            if a.own is None:  # which position belongs where
                chosen += ' ' + ' '.join(map(str, np.unique(W, axis=0, return_inverse=True)[1].ravel()))
            if m.regroup:
                chosen += ' after ' + (', '.join(m.regroup.log) or 'no change')
            took = time.perf_counter() - start
            if a.save:
                name = f'{a.data}_{"M" if a.half_mirrored else "S" if a.shuffled else "O"}{"_place" if a.place else ""}{"_stay" if a.stay else ""}_{a.gates}_{seed}.npz'
                np.savez_compressed(os.path.join(a.save, name), A=m.A, B=m.B, T=m.T, live=live, W=W, worths=worths, memory=a.memory)
            train, test = (100 * float((m.run(x).argmax(0) != z).mean()) for x, z in ((X, y), (Xt, yt)))
            loss = softmax(m.run(X), y, np.float32(1 / (m.c.votes * P) ** .5), np.zeros((10, len(y)), np.float32))
            print(f'{"half mirrored" if a.half_mirrored else "shuffled" if a.shuffled else "in order"}{", place as input" if a.place else ""} | {f"own weight {a.own:g}" if a.own is not None else f"held {a.held:g}, memory {a.memory:g}, ridge {a.ridge:g}, {"stay" if a.stay else "blind" if a.blind else f"explain {a.explain:g} (here {m.part:.2f}), enough {a.enough:g}{", rival one" if a.rival == "one" else ""}{"" if a.regroup is None else f", regroup {a.regroup:g}"}" if a.groups and a.explain is not None else f"enough {a.enough:g}" if a.groups else f"loyal {a.loyal:g}"}"}, begin {a.begin:g}, sharpness {a.sharp0:g} to {a.sharp:g}{chosen} | seed {seed} | wrong: train {train:5.1f}% test {test:5.1f}% | loss {loss:.0f} | regression: weight on itself / on the first or last four from there / gates alike [worth of each way, last the regression], over time: {" ".join(track)} | {"at work per position %.0f, different gates %d" % counted(m, live)} | {took:.0f} s', flush=True)
