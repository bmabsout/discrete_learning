"""
Shared along this map or not? Judged on one circuit, without a second learning run (after R3jt's judge of cuts, common_rule_data part 4).

A circuit is learned with sharing along a map from the known curves. For some of its slots the known curves choose
  common     the best change of the gate made at all its places together (relative to the place), and
  separate   the best change for every part of the places by itself: parts are single places (`each`) or the two halves of the map (`halves`).
Third measure, `alone`: every place's own best change made alone and its effects added up, less those of the common change added up the same way.
Both may choose to change nothing. Choices are by exact loss on the known curves. New curves say what separate saves beyond common:
one number per curve, added over the slots, all else in the circuit fixed. z = sum / its standard error over the curves.
z > 3: sharing along this map is to be given up. z well below 0: separate changes only fit noise.

  python judge_sharing.py --structure wide [--places wrong] --data 7       wide, base, mirror, given as in prequential_convolution.py
"""
import argparse

import numpy as np
from numba import get_num_threads

from from_scratch import KIND, P, SCALES, TABLES, Circuit, each_place, learn, prepare, swap
from scaling import readers
from shared_scaling import softmax
from stacked import effects

WAYS = {'given': ('given', 0, 7), 'wide': ('given', 0, 39), 'base': ('copies', 1, 39), 'mirror': ('mirror', 0, 7)}


def losses(m, X, y):
    """Nats per curve"""
    z = m.run(X)[1] * SCALES[m.s].astype(np.float64)
    z -= z.max(0)
    return np.log(np.exp(z).sum(0)) - z[y, np.arange(len(y))]


class Look:
    """What single gates are worth on some curves: q (places, curves), the loss with output 0 less that with output 1"""
    def __init__(self, m, X, y):
        n, E = get_num_threads(), X.shape[1]
        self.m, self.y, self.s = m, y, m.s
        self.V, S = m.run(X)
        A, B, self.T = m.unroll()
        self.live = m.alive(A, B, self.T)
        self.code, self.links = (A, B), readers(m.d, A, B, self.T, self.live, len(self.V))
        self.prob = np.zeros((m.J, E), np.float32)
        softmax(S.astype(np.int64), y, np.float32(SCALES[m.s]), self.prob)
        N = m.at[-1]
        self.room = np.zeros((n, N, E), np.uint8), np.zeros((n, N), np.uint8), np.zeros((n, N), np.int64), np.zeros((n, m.J, E), np.int16)

    def q(self, k, ps):
        out = np.zeros((len(ps), len(self.y)), np.float32)
        effects(self.m.d + k * P + ps, self.m.d, self.m.at, *self.code, self.T, self.V, self.live, self.m.votes * P, self.prob, self.y, np.float32(SCALES[self.s]), *self.room, out)
        return np.nan_to_num(out, copy=False, posinf=1e4, neginf=-1e4)


def judge(m, known, new, slots, wires, rng, fitted=None):
    own = m.s
    fitted = own if fitted is None else fitted  # the sharpness for the new curves
    Lk, base_k = Look(m, *known), losses(m, *known).sum()
    m.s = fitted
    Ln, base_n = Look(m, *new), losses(m, *new)
    m.s = own
    out = {w: [] for w in ('each', 'halves', 'alone')}
    byplace, chosen = np.zeros(P), []
    use = Lk.live[m.d:].reshape(m.K, P) & (m.T > 0)

    def with_changes(k, changes, curves):
        """changes: [(places, channels, distances (places, 2), table)]"""
        old = m.C[k].copy(), m.O[k].copy(), m.T[k].copy()
        for ps, c, o, t in changes:
            m.C[k, ps], m.O[k, ps], m.T[k, ps] = c, o, t
        m.s = fitted if curves is new else own
        l = losses(m, *curves)
        m.s = own
        m.C[k], m.O[k], m.T[k] = old
        return l

    groups = []
    for k in range(m.K):  # places that share one gate now
        ps = np.flatnonzero(use[k])
        if m.way == 'mirror':
            groups += [(k, np.array([p, P - 1 - p])) for p in ps[ps < P // 2] if use[k, P - 1 - p]]
        elif len(ps):
            x, of, n = np.unique(np.concatenate([m.C[k, ps], m.O[k, ps], m.T[k, ps, None]], 1), axis=0, return_inverse=True, return_counts=True)
            ps = ps[of.ravel() == n.argmax()]
            if len(ps) >= P // 2:
                groups.append((k, ps))
    groups = [groups[i] for i in rng.permutation(len(groups))[:slots]]
    for k, ps in groups:
        turn = np.where(ps == ps[0], 1, -1) if m.way == 'mirror' else np.ones(len(ps), int)
        c, o, t = m.C[k, ps[0]].copy(), m.O[k, ps[0]].copy(), m.T[k, ps[0]]
        q, qn = Lk.q(k, ps), Ln.q(k, ps)
        gains, what = [], []
        for side in range(2):
            draws = m.draw(k, ps[0], wires)
            if m.way != 'given':
                draws = draws[0], rng.integers(-m.window if m.way == 'copies' else 1 - P, (m.window if m.way == 'copies' else P - 1) + 1, wires)
            cand = np.stack([np.concatenate([[x[side]], z]) for x, z in zip((c, o), draws)])
            F = np.empty((len(ps), wires + 1, 4), np.float32)
            each_place(Lk.V, m.rows(cand[0][:, None], cand[1][:, None] * turn, ps[None]), m.rows(c[1 - side], o[1 - side] * turn, ps), q, F)
            gains.append(F @ TABLES - (q * Lk.V[m.d + k * P + ps]).sum(1)[:, None, None])
            what.append(cand)
        G = np.stack(gains, 1).reshape(len(ps), -1)  # (places, all changes)

        def change(u, some):
            side, i, table = np.unravel_index(u, (2, wires + 1, 16))
            c1, o1 = c.copy(), o.copy()
            c1[side], o1[side] = what[side][0][i], what[side][1][i]
            return ps[some], c1, o1[None] * turn[some][:, None], table if side == 0 else swap(table)

        def best(tries):  # nothing is the first
            l = [base_k] + [with_changes(k, x, known).sum() for x in tries]
            return ([[]] + tries)[int(np.argmin(l))]

        def top(some, n=4):
            v = G[some].sum(0)
            return [[change(u, some)] for u in np.argsort(-v)[:n]]
        everywhere = np.arange(len(ps))
        common = best(top(everywhere, 8))
        single = G.argmax(1)
        order = np.argsort(-G[everywhere, single])
        each = best([[change(single[i], np.array([i])) for i in order[:n]] for n in (40, 20, 10, 5, 2, 1) if n <= len(ps)] if len(ps) > 2 else [[change(single[i], np.array([i])) for i in s] for s in ((0, 1), (0,), (1,))])
        after = with_changes(k, common, new)
        out['each'].append(after - with_changes(k, each, new))
        if len(ps) > 2:
            sides = [best(top(s)) for s in (np.flatnonzero(ps < P // 2), np.flatnonzero(ps >= P // 2)) if len(s)]
            halves = best([sum(sides, [])] + sides)
            out['halves'].append(after - with_changes(k, halves, new))
        def on_new(i, c1, o1, t1):  # one place, alone
            a, b = (Ln.V[m.rows(c1[j], o1[j], ps[i])].astype(int) for j in range(2))
            return qn[i] * ((t1 >> (a + 2 * b) & 1).astype(float) - Ln.V[m.d + k * P + ps[i]])
        alone = np.zeros(len(Ln.y))
        for i in everywhere:
            if G[i, single[i]] > 0:
                _, c1, o1, t1 = change(single[i], np.array([i]))
                gain = on_new(i, c1, o1[0], t1)
                byplace[ps[i]] += gain.sum()
                alone += gain
            if common:
                alone -= on_new(i, common[0][1], common[0][2][i], common[0][3])
        out['alone'].append(alone)
        chosen.append((bool(common), len(each), base_n.sum() - after.sum()))
    return out, byplace, chosen, len(groups), base_k, base_n.sum()


def judge_window(m, known, new, wires, rng, fitted):
    """For circuits shared with a window: the best change of a slot's gate with a new wire inside the window (common) against the best
    one with any distance (separate), as many candidates again. Effects of the places added up, all else fixed"""
    own = m.s
    Lk = Look(m, *known)
    m.s = fitted
    Ln = Look(m, *new)
    m.s = own
    ps, rows, far = np.arange(P), [], 0
    use = Lk.live[m.d:].reshape(m.K, P)
    for k in np.flatnonzero(use.all(1) & (m.T > 0).all(1)):
        c, o, q, qn = m.C[k, 0], m.O[k, 0], Lk.q(k, ps), Ln.q(k, ps)
        best = [(-np.inf,)] * 2
        for side in range(2):
            ch, near = m.draw(k, 0, 2 * wires)
            any_ = rng.integers(1 - P, P, 2 * wires)
            dist = np.where(np.arange(2 * wires) < wires, near, any_)
            F = np.empty((P, 2 * wires, 4), np.float32)
            each_place(Lk.V, m.rows(ch[:, None], dist[:, None], ps[None]), m.rows(c[1 - side], o[1 - side], ps), q, F)
            v = (F @ TABLES).sum(0) - (q * Lk.V[m.d + k * P + ps]).sum()
            for w, part in enumerate((v[:wires], v)):
                i, t = np.unravel_index(part.argmax(), part.shape)
                if part[i, t] > best[w][0]:
                    best[w] = part[i, t], side, ch[i], dist[i], t
        out = []
        for _, side, chan, d, t in best:
            a, b = Ln.V[m.rows(chan, d, ps)].astype(int), Ln.V[m.rows(c[1 - side], o[1 - side], ps)].astype(int)
            out.append((qn * ((t >> (a + 2 * b) & 1).astype(float) - Ln.V[m.d + k * P + ps])).sum(0))
        far += abs(best[1][3]) > m.window
        rows.append(out[1] - out[0])
    return rows, far


def suits(m, X, y):
    """The sharpness (index in SCALES) with the least loss on these curves; never the test curves"""
    S = m.run(np.ascontiguousarray(X))[1].astype(np.int64)
    return int(np.argmin([softmax(S, y, np.float32(x), np.zeros(S.shape, np.float32)) for x in SCALES]))


def z(rows):
    s = np.sum(rows, 0)
    return s.sum(), s.sum() / (s.std(ddof=1) * len(s) ** .5 + 1e-12)


def check():
    """Effects of single gates on new curves are the exact changes of the loss; and the judge leaves the circuit as it was"""
    X, y, *_ = prepare(400, 7, 8)
    for structure in ('wide', 'mirror', 'base'):
        way, price, window = WAYS[structure]
        m = Circuit(8, [16, 16], 3, 10, np.random.default_rng(0), way, float(price), window, False, way == 'copies', structure == 'base')
        learn(m, X[:, :200], y[:200], steps=150, sharp=1., awake=True)
        L, l = Look(m, X[:, 200:], y[200:]), losses(m, X[:, 200:], y[200:])
        for g in np.random.default_rng(1).choice(np.flatnonzero(L.live[m.d:]), 12):
            k, p = divmod(int(g), P)
            old, m.T[k, p] = m.T[k, p], 15 - m.T[k, p]
            real = l - losses(m, X[:, 200:], y[200:])
            m.T[k, p] = old
            v = L.V[m.d + g].astype(int)
            assert np.allclose(L.q(k, np.array([p]))[0] * (1 - 2 * v), real, atol=2e-3), structure
        before = m.C.copy(), m.O.copy(), m.T.copy()
        out, *_ = judge(m, (X[:, :200], y[:200]), (X[:, 200:], y[200:]), 4, 32, np.random.default_rng(2))
        assert all((a == b).all() for a, b in zip(before, (m.C, m.O, m.T)))
        print(structure, {w: z(r) for w, r in out.items() if r})
    print('effects on new curves equal the exact changes; the circuit is unchanged by the judge')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check', action='store_true')
    p.add_argument('--structure', choices=WAYS, default='wide')
    p.add_argument('--places', choices=['true', 'wrong'], default='true')
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--order', type=int, default=1)
    p.add_argument('--known', type=int, default=2000)
    p.add_argument('--seconds', type=float, default=.225, help='to learn, for every known curve')
    p.add_argument('--slots', type=int, default=999)
    p.add_argument('--wires', type=int, default=128)
    p.add_argument('--save')
    p.add_argument('--load', help='judge this circuit instead of learning one')
    p.add_argument('--fit', action='store_true', help='new curves are judged with the sharpness that suits them best, one of 31: overconfident votes make any change look good')
    p.add_argument('--new', type=int, default=0, help='curves that judge, 0: all that are left of 4000')
    a = p.parse_args()
    if a.check:
        check()
        raise SystemExit
    X, y, Xt, yt = prepare(4000, a.data, 8, a.places == 'wrong')
    order = np.random.default_rng([a.data, a.order, 1]).permutation(len(y))
    X, y = np.ascontiguousarray(X[:, order]), y[order]
    way, price, window = WAYS[a.structure]
    m = Circuit(8, [128] * 2, 12, 10, np.random.default_rng([a.order, 4]), way, float(price), window, False, way == 'copies', a.structure == 'base')
    if a.load:
        with np.load(a.load) as f:
            m.C[:], m.O[:], m.T[:], m.s, m.steps = f['C'], f['O'], f['T'], int(f['s']), 0
    else:
        learn(m, X[:, :a.known], y[:a.known], seconds=max(60, a.seconds * a.known), sharp=1., awake=True)
    if a.save:
        np.savez(a.save, C=m.C, O=m.O, T=m.T, s=m.s)
    n = a.known
    X, y = X[:, :n + a.new if a.new else None], y[:n + a.new if a.new else None]
    fitted = m.s
    if a.fit:
        fitted = suits(m, X[:, n:], y[n:])
    if a.structure == 'given':
        rows, far = judge_window(m, (X[:, :n], y[:n]), (X[:, n:], y[n:]), a.wires, np.random.default_rng([a.order, 9]), fitted)
        print(f'window{" wrong places" if a.places == "wrong" else ""} data {a.data}{" fitted" if a.fit else ""} known {n} new {len(y) - n} | test {100 * (m.run(Xt)[1].argmax(0) != yt).mean():.1f}% | slots {len(rows)}, far wire chosen {far} | ' + 'any distance saves {:.1f} z {:.2f}'.format(*z(rows)))
        raise SystemExit
    out, byplace, chosen, count, known, new = judge(m, (X[:, :n], y[:n]), (X[:, n:], y[n:]), a.slots * (P // 2 if way == 'mirror' else 1), a.wires, np.random.default_rng([a.order, 9]), fitted)
    test = 100 * (m.run(Xt)[1].argmax(0) != yt).mean()
    print(f'{a.structure}{" wrong places" if a.places == "wrong" else ""} data {a.data}{" fitted" if a.fit else ""} known {n} new {len(y) - n} | steps {m.steps} test {test:.1f}% nats per curve known {known / n:.3f} new {new / (len(y) - n):.3f} | gates judged {count}, common change chosen {sum(x[0] for x in chosen)}, separate places changed {np.mean([x[1] for x in chosen]):.1f}, common saves on new {sum(x[2] for x in chosen):.0f} | '
          + ' | '.join('{}: separate saves {:.1f} z {:.2f}'.format(w, *z(r)) for w, r in out.items() if r) + ' | single departures on new, by place: ' + ' '.join(f'{x:.0f}' for x in byplace))
