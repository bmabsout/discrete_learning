"""
The structure of a loop, found by changes of a running circuit. The third kind of circuit for structure_learner.py.

A sequence of curves has one label. Step t calls a reader (curve -> one of 16 nameless symbols) and a table (state, symbol
-> state), as in read_loop.py. Which steps share a reader, and which share a table? For each of the two sides the
structure is a period p of 1 to 4 and a partition of the steps modulo p. "Step modulo period" is all the language there
is; so a structure says something about sequences of any length. Start: one reader, one table.

changes   from period 1 to period 2, 3 or 4 with all parts apart; one part in two; two parts joined; another period.
          A part that is separated starts as a copy of the one it comes from, tables that are joined add their counts.
          Symbols are nameless, so a reader that is separated names them anew and needs a table of its own: 'both' separates
          the tables in the same way and forgets them; they are learned again from short sequences to long ones, the
          readers go on from what they are. If tables are joined that had readers of their own, the symbols of one are
          renamed to fit the other, so a table that turns out to be common is found by the join
code      per side ln 4 for the period and ln(number of partitions of p things). The new curves judge the rest

The learner is StructureLearner: blocks of new sequences, changed copies and an unchanged one learn beside the circuit,
a change is accepted if nats saved on the new sequences - growth of code > ln(1 + changes tried) + 1.16 standard errors
and the unchanged copy is not better. All copies learn equally long. The tables stay soft until all is known; then they become certain as in read_loop.py.

Lengths 1 to 5: with lengths up to 4 periods 3 and 4 of the tables are the same thing, since step 0 only uses the start.
Worlds: sum10, alternate (+c, -c), mirror (sum10, every second curve upside down), three (+c, -c, +3c). All modulo 10.

  python loop_circuit.py check
  NUMBA_NUM_THREADS=1 python loop_circuit.py learn --world mirror --data 7
"""
import argparse
import itertools
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

import read_loop as rl
from scaling import curves
from structure_learner import StructureLearner

LONG = 12  # after so many steps every structure repeats
BELL = {1: 1, 2: 2, 3: 5, 4: 15}
RIGHT = dict(sum10=('A', 'A'), alternate=('A', 'AB'), mirror=('AB', 'A'), three=('A', 'ABC'))
MULTIPLY = dict(sum10=(1,), mirror=(1,), alternate=(1, -1), three=(1, -1, 3))


def machine(world):
    """(next[state, class], label[state], start): the phase is part of the state"""
    by = MULTIPLY[world]
    s, c = np.arange(10 * len(by))[:, None], np.arange(10)
    k = s // 10
    return (s % 10 + np.array(by)[k] * c) % 10 + 10 * ((k + 1) % len(by)), np.arange(10 * len(by)) % 10, 0


def able(world, of, step):
    """Can these parts be right? Symbols are nameless, so a reader may name class c as a * c: then +c, -c needs two tables or two readers, not both"""
    a, b, by = along(of, LONG), along(step, LONG), np.resize(MULTIPLY[world], LONG)
    if world == 'mirror' and set(a[::2]) & set(a[1::2]):
        return False
    return any(all((scale[a[t]] * by[t] - scale[a[z]] * by[z]) % 10 == 0 for t in range(LONG) for z in range(t) if b[t] == b[z])
               for scale in itertools.product((1, 3, 7, 9), repeat=a.max() + 1))


def canon(parts):
    """The shortest period, and parts named in the order of their first step: 'ABAB' -> 'AB'"""
    p = next(p for p in range(1, len(parts) + 1) if len(parts) % p == 0 and parts == parts[:p] * (len(parts) // p))
    names = {}
    return ''.join(names.setdefault(x, 'ABCD'[len(names)]) for x in parts[:p])


def along(parts, steps):
    """Number of the part that each step uses"""
    return np.array(['ABCD'.index(parts[t % len(parts)]) for t in range(steps)])


def moves(parts):
    """Structures that one change leads to"""
    out = []
    for a, b in itertools.combinations(sorted(set(parts)), 2):
        out.append(canon(parts.replace(b, a)))
    if len(parts) > 1:
        for long in {len(parts), 2 * len(parts)} & {2, 3, 4}:
            row = parts * (long // len(parts))
            for a in sorted(set(row)):
                at = [t for t in range(long) if row[t] == a]
                for n in range(1, len(at)):
                    for some in itertools.combinations(at[1:], n):
                        new = canon([('new' if t in some else x) for t, x in enumerate(row)]) if len(set(row)) < 4 else None
                        out += [new] if new else []
    out += ['ABCD'[:p] for p in (2, 3, 4)]
    return [x for x in dict.fromkeys(out) if x != parts]


class LoopCircuit:
    log = None  # is told after learning how far separated readers have moved apart

    def __init__(self, W, L, rng, of='A', step='A', gates=2048, mix=.2, even=.5, first=48000, longest=5):
        self.W, self.L, self.rng, self.of, self.step = W, L, rng, of, step
        self.gates, self.mix, self.even, self.first, self.longest = gates, mix, even, first, longest
        self.forgot = False  # the tables start from nothing when learning goes on
        self.m = self.circuits = None  # the gates of the readers, (A, B, T) each

    def know(self, X, y):
        self.X, self.y = X, y
        if self.m:
            self.keep()
        self.build()

    def keep(self):
        """What the circuit is, without the sequences it learns from"""
        self.circuits = [(R.c.A.copy(), R.c.B.copy(), R.c.T.copy()) for R in self.m.readers]
        self.kept = self.m.T.copy(), self.m.O.copy(), self.m.N.copy()

    def build(self):
        seq = self.X.T
        used = np.unique(seq[seq >= 0])
        place = np.full(self.W.shape[1] + 1, -1)
        place[used] = np.arange(len(used))
        self.used = used
        m = rl.Loop(np.ascontiguousarray(self.W[:, used]), np.ascontiguousarray(place[seq]), (seq >= 0).sum(1), self.y, self.L, self.rng, self.gates,
                    reader=along(self.of, self.longest), step=along(self.step, self.longest))
        m.even = self.even
        if self.circuits:
            for R, what in zip(m.readers, self.circuits):
                R.c.A[:], R.c.B[:], R.c.T[:] = what
                R.start()
                R.Q = R.now()
                m.Q[R.mine] = R.Q[:len(R.mine)]
            m.T, m.O = self.kept[0].copy(), self.kept[1].copy()
            m.refresh()
        self.m = m

    def noise(self, share):
        """The tables a little more random: (1 - share) of what they were"""
        m, rng = self.m, self.rng
        T = rl.as_table(rng.integers(0, rl.S_ - 1, m.T.shape[:3]), .5)
        O = rl.as_labels(rng.integers(0, self.L, rl.S_), self.L, .5)
        m.T, m.O = (1 - share) * m.T + share * T, (1 - share / 2) * m.O + share / 2 * O
        m.refresh()

    def learn(self, steps, look=False):
        m, rng = self.m, self.rng
        steps = steps // 2 if look else steps  # before the trials; after a proposal every copy learns equally long
        if self.first and self.circuits is None:  # from nothing: longer and longer sequences
            for k in range(1, self.first + 1):
                stage = min(int(k / (.12 * self.first)), self.longest - 1)
                if k == 1 or stage > min(int((k - 1) / (.12 * self.first)), self.longest - 1):
                    m.use(np.flatnonzero(m.n <= stage + 1))
                m.step_reader(rng)
                if k % 20 == 0 and k > .06 * self.first:
                    m.tables()
            self.first = 0
        if self.forgot:
            self.relearn(steps)
        else:
            if self.mix:
                self.noise(self.mix)
            for k in range(1, steps + 1):
                m.step_reader(rng)
                if k % 20 == 0:
                    m.tables()
        if self.log and len(m.readers) > 1:
            self.log(f'  readers {self.of} table {self.step}: ' + ', '.join('part %s against A: %.0f%% of the gates at work and %.0f%% of the symbols differ' % ('ABCD'[k], *self.apart(k)) for k in range(1, len(m.readers))))

    def relearn(self, steps):
        """Tables from nothing, longer and longer sequences; the readers go on. After one curve the state is the symbol, its label is open"""
        m, rng, stage = self.m, self.rng, -1
        T = rng.gamma(1., size=m.T.shape)
        T[m.step[0], -1] = .1 / (rl.S_ - 1) + .9 * np.eye(rl.U_, rl.S_)
        T[..., -1] = 0
        m.T, m.O = T / T.sum(-1, keepdims=True), np.full((rl.S_, self.L), 1 / self.L)
        for k in range(1, steps + 1):
            if min(int(k / (.12 * steps)), self.longest - 1) != stage:
                stage = min(int(k / (.12 * steps)), self.longest - 1)
                m.use(np.flatnonzero(m.n <= stage + 1))
            m.step_reader(rng)
            if k % 20 == 0:
                m.tables()
        self.forgot = False

    def apart(self, k):
        """Percent of the gates at work, and of the symbols given to all known curves, in which reader k differs from the first"""
        a, b = self.m.readers[0], self.m.readers[k]
        live = (a.live | b.live)[a.d:]
        gates = (a.c.A != b.c.A) | (a.c.B != b.c.B) | (a.c.T != b.c.T)
        W = rl.pack(np.ascontiguousarray(self.W[:, self.used]))
        u, v = (rl.says(R, W, len(self.used)).argmax(1) for R in (a, b))
        return 100 * gates[live].mean(), 100 * (u != v).mean()

    def finish(self, tries):
        """Certain tables, as in read_loop.py"""
        m = self.m
        m.even = 0.
        m.harden()
        m.improve()
        for k in range(1, tries + 1):
            m.step_reader(self.rng)
            if k % 1000 == 0 or k == tries:
                m.improve()
                if m.merge():
                    m.improve()

    def run(self, X):
        """ln P(label): (labels, sequences)"""
        m, seq = self.m, X.T
        n, out = (seq >= 0).sum(1), np.zeros((len(seq), self.L))
        used = np.unique(seq[seq >= 0])
        place = np.zeros(self.W.shape[1], int)
        place[used] = np.arange(len(used))
        P = [rl.says(R, rl.pack(np.ascontiguousarray(self.W[:, used])), len(used)) for R in m.readers]
        T, O = (rl.as_table(m.F, m.eps), rl.as_labels(m.o, m.L, m.eps)) if m.hard else (m.T, m.O)
        for k in np.unique(n):
            rows = np.flatnonzero(n == k)
            Q = np.concatenate([P[m.of[t]][place[seq[rows, t]]] for t in range(k)])
            out[rows] = rl.run_soft(Q, T, m.step, O, np.arange(len(rows) * k).reshape(k, -1).T)
        return np.log(np.maximum(out, 1e-9)).T

    def copy(self, rng):
        self.keep()
        t = LoopCircuit(self.W, self.L, rng, self.of, self.step, self.gates, self.mix, self.even, 0, self.longest)
        t.X, t.y, t.circuits, t.kept = self.X, self.y, self.circuits, self.kept
        t.build()
        return t

    def changes(self, most):
        """Joins first, then what this structure has not tried, then the others in random order"""
        ways = [('table', self.step, x) for x in moves(self.step)]
        for x in moves(self.of):
            more = len(set(x)) > len(set(self.of))
            ways.append(('both', f'{self.of}/{self.step}', x) if more else ('reader', self.of, x))
        if len(ways) > most:
            tried = getattr(self, 'seen', set())
            luck = self.rng.random(len(ways))
            order = sorted(range(len(ways)), key=lambda i: (ways[i][0] == 'both' or len(set(ways[i][2])) >= len(set(ways[i][1])), ways[i] in tried, luck[i]))
            ways = [ways[i] for i in order[:most]]
        return [(w, w) for w in ways]

    def apply(self, what):
        side, old, new = what
        forget, old = side == 'both', old.split('/')[0]
        self.keep()
        a, b = along(old, LONG), along(new, LONG)
        comes = [sorted(set(a[b == k].tolist())) for k in range(b.max() + 1)]  # the old parts that a new part takes over
        if side != 'table':
            seen = [len(R.mine) for R in self.m.readers]
            self.circuits = [tuple(v.copy() for v in self.circuits[max(c, key=lambda i: seen[i])]) for c in comes]
            self.of = new
            if forget:
                self.step, self.forgot = new, True
                self.kept = np.repeat(self.kept[0][:1], len(set(new)), 0), self.kept[1], None
        else:
            T, O, N = self.kept
            N = N.copy()
            made, of = [], along(self.of, LONG)
            for c in comes:
                for k in c[1:]:
                    mine, base = set(of[a == k].tolist()), set(of[a == c[0]].tolist())
                    if not mine & base:
                        to = linear_sum_assignment(-np.einsum('suz,svz->uv', N[k], np.log(T[c[0]] + 1e-3)))[1]
                        N[k][:, to] = N[k].copy()
                        for r in mine:
                            self.rename(r, to)
            for c in comes:
                if len(c) == 1:
                    made.append(T[c[0]].copy())
                else:
                    t = N[c].sum(0) + .02
                    t[..., -1] = 0
                    made.append(t / t.sum(-1, keepdims=True))
            self.kept, self.step = (np.array(made), O, None), new
        self.build()

    def rename(self, r, to):
        """Reader r says to[u] where it said u: its groups of votes change places"""
        c = self.m.readers[r].c
        first = c.K - c.J * c.votes
        for v in self.circuits[r]:
            old = v[first:].reshape(c.J, c.votes).copy()
            v[first:].reshape(c.J, c.votes)[to] = old

    def code(self):
        return sum(np.log(4) + np.log(BELL[len(x)]) for x in (self.of, self.step))

    def neighbours(self):
        return []

    def same(self, other):
        return (self.of, self.step) == (other.of, other.step)

    def name(self, what):
        return f'{what[0]} {what[1]}>{what[2]}'

    def shape(self):
        return f'reader {self.of} table {self.step}'


class LoopLearner(StructureLearner):
    """StructureLearner with blocks from `known` sequences on, and ln(1 + tried)"""

    always = True

    def __init__(self, *a, known=666, factor=2 ** .5, **k):
        super().__init__(*a, **k)
        self.known, self.factor, self.tried = known, factor, {None}

    def learn(self):
        E, stops = len(self.y), []
        n = float(self.known)
        while n < E / (1 + (self.factor - 1) / 2):
            stops.append(round(n))
            n *= self.factor
        for n, new in zip(stops, stops[1:] + [E]):
            self.circuit.seen = self.tried
            self.block(n, new)
        self.circuit.know(self.X, self.y)
        self.circuit.learn(self.each)
        self.circuit.finish(self.steps)
        return self


def direct(c, y, r, lengths=(4, 8, 16, 32, 256), many=4000):
    """Wrong in percent with the tables alone: the true classes as the symbol that each reader mostly gives them. None: two classes share one"""
    m, symbols = c.m, []
    for R in m.readers:
        C = rl.names(m.Q[R.mine].argmax(1), y[c.used[R.mine]])[1]
        u = C.argmax(0)
        if len(set(u.tolist())) < 10:
            return None
        symbols.append(u)
    symbols, rng, out = np.array(symbols), np.random.default_rng(6), []
    for L in lengths:
        q = rng.integers(0, 10, (many, L))
        of, step = along(c.of, L), along(c.step, L)
        out.append(100 * float((rl.run_hard(m.F, step, m.o, symbols[of, q]) != rl.label(r, q)).mean()))
    return out


def data(a):
    x, y, xt, yt = curves(a.curves, a.data)
    x = x.astype(np.float32)
    rng, r = np.random.default_rng(a.seed), machine(a.world)
    seq, n = rl.sequences(y, list(range(1, a.longest + 1)), rng)
    if a.world == 'mirror':
        x[seq[:, 1::2][seq[:, 1::2] >= 0]] *= -1
    lab = np.array([rl.label(r, y[i[i >= 0]][None])[0] for i in seq])
    return np.ascontiguousarray(rl.bits(x, (x,))[0]), y, seq.T, lab, r, rng


def run(a):
    W, y, X, lab, r, rng = data(a)
    start = time.perf_counter()
    LoopCircuit.log = lambda self, h: print(h, flush=True)
    c = LoopCircuit(W, 10, rng, gates=a.gates, mix=a.mix, even=a.even, first=a.first, longest=a.longest)
    s = LoopLearner(c, X, lab, rng, a.each, a.rivals, 1, a.steps, known=a.known, factor=a.factor, last=a.sure, watch=lambda h: print('block ' + h + f' | {time.perf_counter() - start:.0f} s', flush=True)).learn()
    c = s.circuit
    alone = direct(c, y, r)
    right = (c.of, c.step) == RIGHT[a.world]
    print(f'{a.world} data {a.data} seed {a.seed} | {c.shape()} {"RIGHT" if right else "able" if able(a.world, c.of, c.step) else "wrong"} | tables alone, wrong at 4 8 16 32 256: {"two classes share a symbol" if alone is None else " ".join(f"{v:.1f}" for v in alone)}'
          f' | accepted: {", ".join(x[2] for x in s.accepted) or "nothing"} | paid {s.paid:.0f}, guessing {(len(lab) - a.known) * np.log(10):.0f} | loss {c.m.loss:.0f} of {len(lab)}, tables {c.m.cost():.0f} | {time.perf_counter() - start:.0f} s', flush=True)


def check():
    assert canon('ABAB') == 'AB' and canon('BAB' + 'B') == 'ABAA' and canon('AAA') == 'A' and canon('CBA') == 'ABC'
    assert moves('A') == ['AB', 'ABC', 'ABCD'] and set(moves('AB')) == {'A', 'ABC', 'ABCD', 'ABCB', 'ABAC'}
    assert 'A' not in moves('ABC') and {'ABA', 'ABB', 'AAB'} <= set(moves('ABC'))
    assert all(BELL[p] == len({''.join('ABCD'[sorted(set(q), key=q.index).index(v)] for v in q) for q in itertools.product(range(p), repeat=p)}) for p in BELL)
    rng = np.random.default_rng(1)
    for world, by in MULTIPLY.items():  # the machine is the rule
        q = rng.integers(0, 10, (200, 11))
        assert (rl.label(machine(world), q) == (q * np.resize(by, 11)).sum(1) % 10).all()
    assert all(able(w, *x) for w, x in RIGHT.items()) and able('alternate', 'AB', 'A') and able('three', 'ABC', 'A') and able('mirror', 'AB', 'AB')
    assert not any(able(*x) for x in (('alternate', 'A', 'A'), ('three', 'A', 'AB'), ('three', 'AB', 'AB'), ('mirror', 'A', 'AB'), ('mirror', 'ABA', 'A')))
    a = argparse.Namespace(curves=600, data=7, seed=1, world='three', longest=5)
    W, y, X, lab, r, rng = data(a)
    c = LoopCircuit(W, 10, rng, gates=256, mix=0., first=300)
    c.know(X, lab)
    c.learn(100)
    P = c.run(X)
    assert abs(np.exp(P).sum(0) - 1).max() < 1e-6 and abs(-P[lab, np.arange(len(lab))].sum() - c.m.loss) < 1e-3 * c.m.loss
    for what in [('reader', 'A', x) for x in ('AB', 'ABC', 'ABCD')] + [('table', 'A', x) for x in ('AB', 'ABC', 'ABCD')]:
        t = c.copy(np.random.default_rng(2))
        assert t.same(c) and np.allclose(t.run(X), P) and t.code() == c.code()
        t.apply(what)  # copies of the shared parts compute the same
        assert not t.same(c) and np.allclose(t.run(X), P) and t.code() > c.code()
        assert len(t.m.readers) == 1 or t.apart(1) == (0, 0)
        t.learn(60)
        assert np.allclose(c.run(X), P) and not np.allclose(t.run(X), P)
        assert len(t.m.readers) == 1 or min(t.apart(1)) > 0
        assert len(t.m.readers) == len(set(t.of)) and len(t.m.T) == len(set(t.step))
        back = t.copy(np.random.default_rng(3))
        back.apply((what[0], what[2], 'A'))
        assert back.same(c)
        t.finish(20)
        Q = t.run(X)
        assert abs(-Q[lab, np.arange(len(lab))].sum() - t.m.loss) < 1e-3 * t.m.loss
    t = c.copy(np.random.default_rng(2))  # readers and tables apart: the readers stay, the tables are learned from nothing
    t.apply(('both', 'A/A', 'AB'))
    assert (t.of, t.step) == ('AB', 'AB') and t.apart(1) == (0, 0) and t.forgot and t.code() > c.code() + 1.3
    t.learn(60)
    assert not t.forgot and len(t.m.rows) == len(lab) and np.allclose(c.run(X), P) and np.allclose(t.m.T.sum(-1), 1)
    assert not t.copy(rng).forgot
    # two tables that are the same but for the names of the symbols: the join finds the names
    c = LoopCircuit(W, 10, np.random.default_rng(6), 'AB', 'AB', gates=256)
    c.know(X, lab)
    c.keep()
    before, to = [v.copy() for v in c.circuits[1]], np.random.default_rng(4).permutation(rl.U_)
    T = rl.as_table(np.random.default_rng(7).integers(0, rl.S_ - 1, (1, rl.S_, rl.U_)), .02)[0]
    other = T.copy()
    other[:, to] = T.copy()
    c.kept = np.array([T, other]), c.kept[1], None
    c.rename(1, to)
    assert any((u != v).any() for u, v in zip(c.circuits[1], before))
    c.build()
    c.apply(('table', 'AB', 'A'))
    assert all((u == v).all() for u, v in zip(c.circuits[1], before)) and len(c.m.T) == 1
    # the direct test: true tables pass, a wrong cell fails
    for world, (of, step) in RIGHT.items():
        r = machine(world)
        c = LoopCircuit(W, 10, rng, of, step, gates=256)
        c.know(X, lab)
        m, F = c.m, np.zeros((len(step), rl.S_, rl.U_), int)
        for k, by in enumerate(MULTIPLY[world]):
            F[k, :10, :10] = (np.arange(10)[:, None] + by * np.arange(10)) % 10
            F[k, -1, :10] = by * np.arange(10) % 10
        m.F, m.o = F, np.arange(rl.S_) % 10
        for R in m.readers:
            m.Q[R.mine] = np.eye(rl.U_)[y[c.used[R.mine]]]
        assert direct(c, y, r) == [0.] * 5
        m.F[-1, 3, 4] += 1
        assert min(direct(c, y, r)) > 0
    out = []
    for z in (lab, None):  # labels of the last block change nothing before it
        if z is None:
            last, z = np.random.default_rng(5).permutation(len(lab))[160:], lab.copy()
            z[last] = (z[last] + 1) % 10
        s = LoopLearner(LoopCircuit(W, 10, np.random.default_rng(4), gates=256, first=200), X, z, np.random.default_rng(5), 40, 6, 1, 20, known=80)
        paid = []
        s.watch = lambda h, s=s, paid=paid: paid.append((s.paid, h))
        s.learn()
        out.append(paid)
    assert len(out[0]) == 3 and out[0][:2] == out[1][:2] and out[0][2] != out[1][2], out
    print('copies and separated parts compute the same; losses equal predictions; right machines pass the direct test, wrong ones not; the last labels change nothing before')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--world', choices=list(RIGHT), default='sum10')
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--curves', type=int, default=8000)
    p.add_argument('--longest', type=int, default=5)
    p.add_argument('--gates', type=int, default=2048)
    p.add_argument('--known', type=int, default=1332, help='sequences before the first decision')
    p.add_argument('--factor', type=float, default=1.19, help='every block makes the known sequences so many times as many')
    p.add_argument('--sure', type=float, default=1.16, help='standard errors that a change must save beyond ln(1 + tried)')
    p.add_argument('--first', type=int, default=48000, help='tries from nothing, longer and longer sequences')
    p.add_argument('--each', type=int, default=8000, help='tries of every copy after a proposal; half as many before it')
    p.add_argument('--steps', type=int, default=20000, help='tries with certain tables at the end')
    p.add_argument('--rivals', type=int, default=6)
    p.add_argument('--mix', type=float, default=.2, help='noise in the tables whenever learning goes on')
    p.add_argument('--even', type=float, default=.5)
    a = p.parse_args()
    check() if a.mode == 'check' else run(a)
