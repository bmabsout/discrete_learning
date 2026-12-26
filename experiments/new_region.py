"""
A new region from few examples. A circuit is learned with one rule everywhere. Then the positions of one region get an unseen
rule, an exact signed permutation of the prepared bits, shown by a few new curves. The circuit stays as it is. Learned is only
the translation of the region: which bit every relay (relays.py) passes there, and whether negated. With the right one the
circuit has exactly its old error.

RULES  turns   each of the 7 filters upside down or not, the window backwards or not (8 bits, at least 4 of them set)
       random  a random signed permutation of all bits
LEARNERS
  nothing   the region is read as before                      left out  the region does not vote
  flips     labels only. Group after group from "as is": the best settings to first order evaluated for real (relays.Teacher.fit)
  together  labels only, units: from several starts until nothing changes (relays_together.fit)
  match     NO labels, WITH ANCHORS. A permutation keeps how the bits depend on each other. From the old curves: a linear prediction of
            every bit in the region from bits that are known. In the new curves every new bit has a likelihood under every old bit's
            prediction, so the best permutation is one linear assignment. Known at first are the bits of windows outside, which overlap
            those of the region: a property of windows on one curve. In the next rounds a bit is predicted from all other bits of its
            window and of the two neighbour windows, as matched so far
  free      the same WITHOUT ANCHORS: nothing outside the region is used. The first round compares the series of every bit over the positions
            of the region, its means and its covariance with itself, which a renaming cannot change; then the same rounds. Curves upside down are
            nearly as likely as they are. The old curves matched to themselves show this image, and the LABELS choose between an end and
            its image. An end whose likelihood per curve is far below that of old curves is known to be wrong: other starts follow.
            Without labels at all the ends are chosen by likelihood alone (--unlabelled)
  once      free, but only the first linear assignment of every start: plain matching of statistics
  Rounds predict as if some inputs were wrong (`trust`): with weights fitted to clean inputs a few wrong matches spoil all others
  far       as match, anchors share no place with the region: windows that end where it begins
  words     labels only, turns only: every one of the 256 rules evaluated
BORDERS (--find): the region is not told. See `find`. No labels.
GATES (--replaced k): in the region k gates at work really differ, one wire and the table drawn anew, only draws that change
  the answer of at least 1% of the curves. The classes of all curves are then the answers of that circuit, so 0% is reachable.
  After the translation `repair` looks for gate versions, by the loss with labels plus their length.
A setting is a unit's (generic, 8) for turns and a bit's (any bit, negated or not) for random.

  python new_region.py check
  python new_region.py learn --rule random --examples 50 200 1000 --method match free
"""
import argparse
import itertools
import os
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

import discover_sharing as ds
import known_structure as ks
import relays
import relays_together
from input_bits import curves, encode, window_bits
from shared_scaling import effects, softmax

P, FILTERS = ks.P, len(ks.FILTERS)
OLD, NEW, SHARP, HERE = 16000, 2000, 1.4, os.path.dirname(os.path.abspath(__file__))


def data(seed):
    """Bits (608, curves, positions) of old, new and test curves, thresholds from the old ones"""
    x, y, xt, yt = curves(OLD + NEW, seed, OLD + NEW)
    out = [window_bits(b, ks.WINDOW, 1)[0] for b in encode(ks.ENCODING, x[:OLD], (x, xt))]
    W, Wt = (np.ascontiguousarray(w.reshape(len(w), -1, P)) for w in out)
    return W[:, :OLD], y[:OLD], W[:, OLD:], y[OLD:], Wt, yt


def draw_rule(name, seed):
    """(source of every new bit, whether it is inverted)"""
    rng = np.random.default_rng(5000 + seed)
    d = len(relays.UNIT)
    if name == 'random':
        return rng.permutation(d), rng.integers(0, 2, d).astype(np.uint8)
    while True:
        word = rng.integers(0, 2, FILTERS + 1)
        if word.sum() >= FILTERS // 2 + 1:
            return turn_rule(word)


def turn_rule(word):
    d = len(relays.UNIT)
    source, no = np.arange(d), np.zeros(d, np.uint8)
    for part, on in (('upside', word[relays.KIND]), ('backwards', np.full(d, word[-1]))):
        s, n = ks.rule(part)
        s, n = np.where(on, s, np.arange(d)), np.where(on, n, 0).astype(np.uint8)
        source, no = source[s], no[s] ^ n
    return source, no


def right_codes(source, no):
    """Setting of every relay that undoes the rule: 2 bit + negated"""
    code = np.empty(len(source), int)
    code[source] = 2 * np.arange(len(source)) + no
    return code


def change(W, region, source, no):
    out = W.copy()
    out[:, :, region] = W[source][:, :, region] ^ no[:, None, None]
    return out


def circuit(seed, gates, steps, W, y, name):
    """The circuit learned with one rule everywhere, kept in a file"""
    path = f'{HERE}/new_region_{name}_{seed}_{gates}_{steps}.npz'
    if not os.path.exists(path):
        rng, start = np.random.default_rng(seed), time.perf_counter()
        m = ks.Zones(len(W), 10, gates // 4, 4, rng, 1)
        ks.learn_zones(m, W, y, rng, steps, 8, price=.1, inputs=.5, sharp0=SHARP, sharp=SHARP)
        np.savez(path, *(w[0] for w in m.Z), seconds=time.perf_counter() - start)
    f = np.load(path)
    return [f[f'arr_{i}'] for i in range(3)], float(f['seconds'])


def translator(Z, gates, region, language):
    """The circuit with two settings of its relays: zone 1 is the region"""
    m = relays.Relays(len(relays.UNIT), 10, gates // 4, 4, np.random.default_rng(0), 2, language)
    for w, z in zip(m.Z, Z):
        w[:, :len(z)] = z
    m.zone, m.R = region.astype(int), 2
    m.sync()
    return m


# ---------------------------------------------------------------- without labels

class Match:
    """
    Likelihood of every new bit under what the old curves predict for every old bit in its place. anchors: near, far or none.
    `store` keeps what is fitted to the old curves, for other regions too
    """

    def __init__(self, X, region, anchors='near', store=None, eps=.01):
        self.held, self.X, self.region, self.anchors, self.eps, self.store = X[:, :1000], X[:, 1000:] if X.shape[1] >= 2000 else X, region, anchors, eps, {} if store is None else store
        self.places = np.flatnonzero(region)

    @staticmethod
    def signs(X, places):
        """(curves, bits of all these places and a constant)"""
        return np.concatenate([2 * X[:, :, p].T.astype(np.float32) - 1 for p in places] + [np.ones((X.shape[1], 1), np.float32)], 1)

    def solve(self, inputs, target, ridge=10.):
        key = (*inputs, 'to', target)
        if key not in self.store:
            if inputs not in self.store:
                F = self.signs(self.X, inputs)
                G = (F.T @ F).astype(np.float64)
                G[np.diag_indices(len(G))] += ridge
                self.store[inputs] = np.linalg.inv(G)
            F = self.signs(self.X, inputs)
            self.store[key] = (self.store[inputs] @ (F.T @ self.signs(self.X, [target])[:, :-1]).astype(np.float64)).astype(np.float32)
        return self.store[key]

    def outside(self):
        """Windows outside that are used: next to every border and 7 places further away. Far: the nearest without a common place"""
        out, r = [], self.region
        if self.anchors == 'far':
            return tuple(p for p in range(P) if (p + ks.WINDOW < P and r[p + ks.WINDOW] and not r[p:p + ks.WINDOW].any()) or (p >= ks.WINDOW and r[p - ks.WINDOW] and not r[p - ks.WINDOW + 1:p + 1].any()))
        for p in range(1, P):
            if r[p] != r[p - 1]:
                step, q = (-1, p - 1) if r[p] else (1, p)
                out += [q + step * k for k in (0, 7) if 0 <= q + step * k < P and not r[q + step * k]]
        return tuple(sorted(set(out)))

    def likelihood(self, prediction, new):
        """(old bits, new bits, negated or not), added up over the curves"""
        p = np.clip((prediction + 1) / 2, self.eps, 1 - self.eps)
        one, no, b = np.log(p), np.log1p(-p), new.astype(np.float32)
        a = (one - no).T @ b.T
        return np.stack([a + no.sum(0)[:, None], one.sum(0)[:, None] - a], 2)

    def first(self, new):
        """From the anchors"""
        F = self.signs(new, self.outside())
        return sum(self.likelihood(F @ self.solve(self.outside(), p), new[:, :, p]) for p in self.places)

    def series(self, new, ridge=.02):
        """Gaussian likelihood of the series of every new bit over the positions of the region, under that of every old bit"""
        def moments(X):
            F = 2 * X[:, :, self.places].astype(np.float32) - 1
            return np.einsum('dep,deq->dpq', F, F, optimize=True) / F.shape[1], F.mean(1)
        key = 'series', *self.places
        if key not in self.store:
            M, mean = moments(self.X)
            C = M - mean[:, :, None] * mean[:, None] + ridge * np.eye(len(self.places))
            self.store[key] = np.linalg.inv(C), mean, np.linalg.slogdet(C)[1]
        (I, mean, size), (M, here), d = self.store[key], moments(new), len(new)
        w = (mean[:, None] @ I)[:, 0]
        base = -.5 * (I.reshape(d, -1) @ M.reshape(d, -1).T + (w * mean).sum(1)[:, None] + size[:, None])
        cross = w @ here.T
        return (new.shape[1] * np.stack([base + cross, base - cross], 2)).astype(np.float32)

    def again(self, new, code, trust):
        """Every bit predicted from all others of its window and of the neighbour windows, as matched so far. trust: a ridge, as if inputs had so much noise"""
        d, E = len(new), self.X.shape[1]
        L, i = np.zeros((d, d, 2), np.float32), np.arange(d)
        read = new.copy()
        read[:, :, self.region] = new[code // 2][:, :, self.region] ^ (code % 2).astype(np.uint8)[:, None, None]
        for p in self.places:
            near = tuple([p] + [q for q in (p - 1, p + 1) if 0 <= q < P and (self.region[q] or self.anchors == 'near')])
            if (near, trust) not in self.store:
                F = self.signs(self.X, near)
                G = (F.T @ F).astype(np.float64) + np.diag(np.append(np.full(len(near) * d, trust * E), 1e-3))
                T = np.linalg.inv(G)
                B = -T[:, :d] / T[i, i]  # the regression of every bit on all others
                B[i, i] = 0
                self.store[near, trust] = B.astype(np.float32)
            L += self.likelihood(self.signs(read, near) @ self.store[near, trust], new[:, :, p])
        return L

    @staticmethod
    def total(L, code):
        return float(L[np.arange(len(code)), code // 2, code % 2].sum())

    @staticmethod
    def choose(L, settings=None):
        """The best code of every old bit: one new bit each, or one setting for each unit"""
        if settings is None:
            side = L.argmax(2)
            _, j = linear_sum_assignment(-L.max(2))
            return 2 * j + side[np.arange(len(L)), j]
        # settings use different new bits, so what a new bit says is taken relative to all old bits (in a permutation this cancels)
        top = L.max((0, 2), keepdims=True)
        L = L - top - np.log(np.exp(L - top).sum((0, 2), keepdims=True))
        flat, code = L.reshape(len(L), -1), np.empty(len(L), int)
        for group, some in zip(relays.MEMBERS, settings):
            code[group] = some[flat[group, some].sum(1).argmax()]
        return code

    most = 30  # rounds, 0: only the first assignment

    def rounds(self, new, start, prior, settings, trust):
        code = self.choose(start, settings)
        for t, n in ((trust, self.most), (.1, 4 * (self.most > 0))):  # at last nearly clean inputs
            for _ in range(n):
                now = self.choose(prior + self.again(new, code, t), settings)
                if (now == code).all():
                    break
                code = now
        return code, self.total(self.again(new, code, .1), code)

    def usual(self):
        """Likelihood per curve of old curves with the right translation, by the same means. The first 1000 old curves are only for this and `image`"""
        key = 'usual', *self.places
        if key not in self.store:
            own = 2 * np.arange(len(self.X))
            self.store[key] = self.total(self.again(self.held, own, .1), own) / self.held.shape[1]
        return self.store[key]

    def image(self):
        """The old curves matched to themselves from the wrong sign: the translation under which curves like these are nearly as likely"""
        key = 'image', *self.places
        if key not in self.store:
            X = self.held
            self.store[key] = self.rounds(X, self.series(X)[:, :, ::-1], 0., None, 10.)
        return self.store[key]

    def run(self, new, settings=None, lost=None, starts=8):
        """(code, what happened). lost: loss with labels of a code"""
        if self.anchors != 'none':
            L = self.first(new)
            code, value = self.rounds(new, L, L, settings, 1.)
            return code, f'likelihood per curve {value / new.shape[1]:.0f}, old curves {self.usual():.0f}'
        rng, series, ends, n = np.random.default_rng(1), self.series(new), [], new.shape[1]
        for i in range(starts):
            some = series if i < 2 or n < 4 else self.series(new[:, rng.choice(n, n // 2, replace=False)])  # later starts: from half of the curves
            trust = 10. if i < 2 else float(rng.choice([3., 10., 30.]))
            ends.append(self.rounds(new, some[:, :, ::-1] if i % 2 else some, 0., settings, trust))
            good = [e for e in ends if e[1] > (1.05 + .35 * n ** -.5) * n * self.usual()]  # fewer curves vary more
            if good:
                break
        found, (own, same) = len(good), self.image()
        good = good or [max(ends, key=lambda e: e[1])]
        if same > 1.3 * self.held.shape[1] * self.usual():
            for code, _ in list(good):
                turned = code[own // 2] ^ (own % 2)
                good.append((turned, self.total(self.again(new, turned, .1), turned)))
        # neighbour windows repeat what a bit says about 16 times, so that the likelihood is worth a 16th of itself beside the loss with labels
        code, value = max(good, key=lambda e: e[1] / 16 - (lost(e[0]) if lost else 0))
        other = [e for e in good if (e[0] == code).mean() < .5]
        return code, f'{len(ends)} starts, {found} likely, {len(other)} other images, likelihood per curve {value / n:.0f}, old curves {self.usual():.0f}'


def pairs(X):
    """Prediction of the bits at every position from those one place before, fitted to the old curves"""
    m = Match(X, np.ones(P, bool))
    return [None] + [m.solve((p - 1,), p) for p in range(1, P)], [2 * X[:, :, p].mean(1) - 1 for p in range(P)]


def evidence(prediction, new, eps=.01):
    p = np.clip((prediction + 1) / 2, eps, 1 - eps)
    return float(np.where(new.T == 1, np.log(p), np.log1p(-p)).sum())


def find(X, new, table, settings, cost, store):
    """
    The one region [b, e) whose bits changed, and its translation. The bits of all curves, read through the translation, have a likelihood:
    the first position by how often every bit is 1, every other one given the position before it. Kept is the region with the
    highest likelihood minus length. Only places where a position no longer follows from the one before it, or an end of the curve, can
    be borders; a first look at every pair of positions as they are gives those.
    """
    couple, mean = table
    alone = [evidence(np.tile(mean[p], (new.shape[1], 1)), new[:, :, p]) for p in range(P)]
    follow = lambda V, p: evidence(Match.signs(V, [p - 1]) @ couple[p], V[:, :, p])
    kept = [alone[0]] + [follow(new, p) for p in range(1, P)]
    broken = [p for p in range(1, P) if kept[p] < alone[p]]
    ends = [0, *broken, P]
    # a rule under which the region's own positions still follow each other leaves only its borders, another one breaks all pairs inside
    tries = sorted({(b, e) for b, e in itertools.combinations(ends, 2) if (b, e) != (0, P)
                    and all(b <= p <= e for p in broken)})
    best = (sum(kept), None, None)
    for b, e in tries:
        region = (np.arange(P) >= b) & (np.arange(P) < e)
        code = Match(X, region, 'near', store).run(new, settings)[0]
        V = new.copy()
        V[:, :, region] = new[code // 2][:, :, region] ^ (code % 2).astype(np.uint8)[:, None, None]
        value = evidence(np.tile(mean[0], (new.shape[1], 1)), V[:, :, 0]) + sum(follow(V, p) for p in range(1, P)) - cost - 2 * np.log(P)
        best = max(best, (value, (b, e), code), key=lambda o: o[0])
    return *best[1:], len(tries)


# ---------------------------------------------------------------- gates that really differ

def replace(m, k, seed, X, live):
    """k gates at work get one new wire and a new table in the region, each changes at least 1% of the answers. Returns the gates"""
    rng, c, done = np.random.default_rng(9000 + seed), m.c, []
    m.run(X)
    before = m.rerun(live).argmax(0)
    while len(done) < k:
        g = rng.choice(np.flatnonzero(live[m.zone == 1][:, c.d:].any(0)))
        if g in done:
            continue
        old = [w[1, g] for w in m.Z]
        m.Z[rng.integers(2)][1, g], m.Z[2][1, g] = rng.integers(c.below[g]), rng.integers(1, 15)
        m.sync()
        now = m.rerun(live).argmax(0)
        if (now != before).mean() < .01:
            for w, o in zip(m.Z, old):
                w[1, g] = o
            m.sync()
        else:
            before = now
            done.append(g)
    m.rerun(live)
    return done


def repair(m, X, y, scale, live, price=1., tries=30, most=40):
    """Versions of gates for the region: all changes of one wire and the table of one gate to first order, the best `tries` for real, the best is kept"""
    c, E = m.c, len(y)
    d, at, prob = c.d, c.at, np.zeros((10, len(y)), np.float32)
    D, moved, queue, shift = np.zeros((1, at[-1], E), np.uint8), np.zeros((1, at[-1]), np.uint8), np.zeros((1, at[-1]), np.int64), np.zeros((1, 10, E), np.int16)
    q, found = np.zeros((c.K, E), np.float32), []
    m.run(X)
    objective = lambda: softmax(m.rerun(live), y, scale, prob) + price * m.description(live)
    now = objective()
    for _ in range(most):
        gates = np.flatnonzero(live[m.zone == 1][:, d:].any(0))
        F = {(g, side): 0. for g in gates for side in (0, 1)}
        for p in np.flatnonzero(m.zone == 1):
            effects(d, at, m.A[p], m.B[p], m.T[p], m.V[p], live[p], live[p], c.votes, 1, prob, y, scale, D, moved, queue, shift, q)
            for g in gates[live[p, d + gates]]:
                for side in (0, 1):
                    F[g, side] = F[g, side] + ds.quadrants(m.V[p], np.arange(c.below[g]), m.V[p][(m.B, m.A)[side][p, g]], q[g])
        plans = []
        for (g, side), f in F.items():
            U = f @ ds.TABLES
            for w, t in {(int(w), int(U[w].argmax())) for w in np.argsort(-U.max(1))[:3]}:
                t2 = t if side == 0 else ds.swap(t)
                stays = m.Z[2][1, g] if side == 0 else ds.swap(m.Z[2][1, g])
                wire = m.Z[side][1, g]
                same = m.Z[1 - side][1, g] == m.Z[1 - side][0, g] and w == m.Z[side][0, g] and t2 == m.Z[2][0, g]
                new = all(z[1, g] == z[0, g] for z in m.Z)
                plans.append((U[w, t] - U[wire, stays] + price * m.word[g] * (int(same) - int(new)), g, side, w, t2))
        best, old = (now - 1e-3, None), [w.copy() for w in m.Z]
        for gain, g, side, w, t in sorted(plans, reverse=True)[:tries]:
            if gain <= 0:
                break
            m.Z[side][1, g], m.Z[2][1, g] = w, t
            m.sync()
            value = objective()
            if value < best[0]:
                best = value, (g, side, w, t)
            for z, o in zip(m.Z, old):
                z[1, g] = o[1, g]
            m.sync()
        if best[1] is None:
            break
        g, side, w, t = best[1]
        m.Z[side][1, g], m.Z[2][1, g] = w, t
        m.sync()
        now = objective()
        found.append(g)
    objective()
    return sorted({g for g in found if any(z[1, g] != z[0, g] for z in m.Z)})


# ----------------------------------------------------------------

def run(a):
    W, y, N, yn, Wt, yt = data(a.data)
    Z, seconds = circuit(a.seed, a.gates, a.steps, W[:, :a.learned], y[:a.learned], f'd{a.data}n{a.learned}')
    region = (np.arange(P) >= a.region[0]) & (np.arange(P) < a.region[1])
    store = {}
    matchers, d = {k: Match(W, region, v, store) for k, v in dict(match='near', far='far', free='none', once='none').items()}, len(W)
    matchers['once'].most = 0
    scale = np.float32(SHARP / (a.gates // 40 * P) ** .5)
    for rule_seed in a.rules:
        source, no = draw_rule(a.rule, rule_seed)
        right, language = right_codes(source, no), 'generic' if a.rule == 'turns' else 'bits'
        N2, Wt2 = change(N, region, source, no), change(Wt, region, source, no)
        m = translator(Z, a.gates, region, language)
        def test(code=None):
            if code is not None:
                m.put(1, np.arange(d), code)
            return 100 * float((m.run(Wt2).argmax(0) != yt).mean())
        own, best = np.arange(d) * 2, test(right)
        live = np.zeros((P, m.c.at[-1]), bool)
        m.look(live)
        work = live[region][:, :d].any(0)
        nothing = test(own)
        m.mute = region
        out = test()
        m.mute = None
        print(f'{a.rule} {rule_seed}, region {a.region[0]}:{a.region[1]}, data {a.data} | circuit: {live[:, d:].any(0).sum()} gates, {work.sum()} relays at work, {seconds:.0f} s | wrong with the right translation {best:.1f}%, nothing {nothing:.1f}%, left out {out:.1f}%', flush=True)
        truth, gates, target_all, target_test = [w.copy() for w in m.Z], [], yn, yt
        if a.replaced:
            m.put(1, np.arange(d), right)
            gates = replace(m, a.replaced, a.seed, N2, live)
            truth = [w.copy() for w in m.Z]
            target_all, target_test = m.run(N2).argmax(0), m.run(Wt2).argmax(0)
            m.Z = [np.concatenate([w[:, :m.c.K], z[:, m.c.K:]], 1) for w, z in zip([np.stack([w[0]] * 2) for w in truth], truth)]
            m.sync()
            print(f'  gates {gates} differ in the region: without them, with the right translation, {100 * float((m.run(Wt2).argmax(0) != target_test).mean()):.1f}% of the test curves get another answer')
        plain = [w[:, :m.c.K].copy() for w in m.Z]
        table = pairs(W) if a.find else None

        def restore():
            for w, z in zip(m.Z, plain):
                w[:, :m.c.K] = z
            m.zone = region.astype(int)
            m.sync()

        def test(code):
            m.put(1, np.arange(d), code)
            return 100 * float((m.run(Wt2).argmax(0) != target_test).mean())

        def lost(code, X, target):
            m.put(1, np.arange(d), code)
            return softmax(m.run(X), target, scale, np.zeros((10, len(target)), np.float32))
        best = test(right)
        for n, method in itertools.product(a.examples, a.method):
            rows = []
            for draw in range(a.draws):
                some = slice(draw * n, (draw + 1) * n) if (draw + 1) * n <= NEW else None
                if some is None:
                    break
                X, target, start, more, where = N2[:, some], target_all[some], time.perf_counter(), '', region
                restore()
                if a.find:
                    span, code, tried = find(W, X, table, m.settings, m.cost * len(m.group), store)
                    more = f'found {span} of {tried}'
                    code = own if span is None else code
                    where = np.zeros(P, bool) if span is None else (np.arange(P) >= span[0]) & (np.arange(P) < span[1])
                elif method in matchers:
                    code, more = matchers[method].run(X, m.settings, None if a.unlabelled else lambda c: lost(c, X, target))
                elif method == 'words':
                    options = [right_codes(*turn_rule(np.array(w))) for w in itertools.product((0, 1), repeat=FILTERS + 1)]
                    code = min(options, key=lambda c: lost(c, X, target))
                else:
                    m.put(1, np.arange(d), own)
                    m.run(X)
                    t = relays.Teacher(m, target, np.random.default_rng(1), a.price, SHARP, 8)
                    m.look(live)
                    if method == 'flips':
                        t.fit(live, 1, sweeps=a.sweeps)
                    else:
                        relays_together.fit(t, live, 1, a.starts)
                    m.teacher, code, more = None, m.codes()[1].copy(), f'tried {t.tried}'
                spent = time.perf_counter() - start
                m.zone = where.astype(int)
                m.sync()
                ok, i = code == right, np.arange(d)
                near = (relays.UNIT[source[code // 2]] == relays.UNIT[i]) & (abs(relays.LEVEL[source[code // 2]] - relays.LEVEL[i]) <= 1) & (code % 2 == no[code // 2])
                err = test(code)
                row = [err, err - best, 100 * ok[work].mean(), 100 * near[work].mean(), lost(code, X, target)]
                m.rerun(live)
                row += [m.cost * m.deviations(live), lost(right, X, target) if not a.find else np.nan]
                if a.replaced:
                    lost(code, X, target)
                    versions = repair(m, X, target, scale, live)
                    fixed = 100 * float((m.run(Wt2).argmax(0) != target_test).mean())
                    more += f' | gates {versions}: wrong {fixed:.1f}%'
                    row.append(fixed)
                    spent = time.perf_counter() - start
                rows.append(row + [spent])
                if a.each:
                    print('   ', draw, ' '.join(f'{v:.1f}' for v in rows[-1]), more, flush=True)
            if not rows:
                continue
            r, spread = np.mean(rows, 0), [f'{np.min(rows, 0)[1]:+.1f} to {np.max(rows, 0)[1]:+.1f}', ''][len(rows) == 1]
            print(f'  {n} curves, {"found" if a.find else method}, {len(rows)} draws: wrong {r[0]:.1f}%, {r[1]:+.1f} ({spread}) | right {r[2]:.0f}%, up to one threshold {r[3]:.0f}% | loss {r[4]:.0f}, length {r[5]:.0f} nats, loss with the right one {r[6]:.0f}'
                  + (f' | with gate versions wrong {r[7]:.1f}%' if a.replaced else '') + f' | {more} | {r[-1]:.1f} s each', flush=True)


# ---------------------------------------------------------------- check

def check():
    rng = np.random.default_rng(0)
    x, y, _, _ = curves(1200, 7, 1200, 300)
    W = window_bits(encode(ks.ENCODING, x, (x,))[0], ks.WINDOW, 1)[0]
    W = np.ascontiguousarray(W.reshape(len(W), -1, P))
    d, old, new = len(W), W[:, :1000], W[:, 1000:1060]
    Z = [w[0] for w in ks.Zones(d, 10, 40, 4, rng, 1).Z]
    region = np.arange(P) >= 20

    # 1. the right setting undoes the rule: the same votes. For turns the 8 settings of a unit can say it
    for name, language in (('turns', 'generic'), ('random', 'bits')):
        m = translator(Z, 160, region, language)
        source, no = draw_rule(name, 3)
        right = right_codes(source, no)
        plain = m.run(new)
        changed = change(new, region, source, no)
        assert (m.run(changed) != plain).any()
        m.put(1, np.arange(d), right)
        assert (m.run(changed) == plain).all()
        if m.settings is not None:
            assert all((s == right[g]).all(1).any() for g, s in zip(m.group, m.settings))
    print('the right translation gives the old votes, and 8 settings per unit can say every rule of turns')

    # 2. the likelihood against single terms, 3. the names of the new bits do not matter, 4. every choice is a permutation
    a = Match(old, region)
    L = a.first(new)
    F = np.concatenate([Match.signs(new, a.outside()) @ a.solve(a.outside(), p) for p in np.flatnonzero(region)], 1)
    places = np.flatnonzero(region)
    for i, j, s in rng.integers(0, (d, d, 2), (40, 3)):
        p = np.clip((F.reshape(60, len(places), d)[:, :, i] + 1) / 2, .01, .99)
        v = new[j][:, places] ^ s
        assert abs(np.log(np.where(v, p, 1 - p)).sum() - L[i, j, s]) < 1e-2 * abs(L[i, j, s])
    source, no = draw_rule('random', 4)
    one, two = a.first(new), a.first(change(new, region, source, no))
    assert np.allclose(one[:, source][:, no == 0], two[:, no == 0], rtol=1e-3) and np.allclose(one[:, source][:, no == 1], two[:, no == 1][:, :, ::-1], rtol=1e-3)
    assert len(set(Match.choose(two) // 2)) == d
    b = Match(old, region, 'none')
    code = b.choose(b.series(new))
    for L in (b.series(new), b.again(new, code, 1.)):
        assert L.shape == (d, d, 2)
    B, p, i = b.store[(20, 21), 1.], 20, 5  # the regression of one bit on all others, solved alone
    F = Match.signs(old, (20, 21)).astype(float)
    keep = np.arange(F.shape[1]) != i
    direct = np.linalg.solve(F[:, keep].T @ F[:, keep] + np.diag(np.append(np.full(2 * d - 1, 1000.), 1e-3)), F[:, keep].T @ F[:, i])
    assert np.allclose(direct, B[keep, i], atol=1e-4)
    assert (b.image()[0] == 2 * ks.rule('upside')[0] + 1).mean() > .95  # found from the curves, not told
    for m1, new1 in ((a, new), (b, new)):  # the end of a search is only renamed too, whatever the rule
        assert ((source, no) is not None) and m1.run(change(new1, region, source, no))[0].shape == (d,)
    print('likelihoods equal separate terms, a rule only renames them, and the choice is a permutation')

    # 5. gate search: loss and description against relays.plain, and with a price of nothing it undoes most of what the other gates cost
    m = translator(Z, 160, region, 'bits')
    live = np.zeros((P, m.c.at[-1]), bool)
    some, zero = W[:, :200], np.zeros((10, 200), np.float32)
    before = m.run(some).argmax(0)
    m.rerun(live)
    gates = replace(m, 4, 1, some, live)
    truth = m.run(some).argmax(0)
    assert (truth != before).any()
    for w in m.Z:
        w[1, :m.c.K] = w[0, :m.c.K]
    m.sync()
    scale = np.float32(4 * SHARP / (4 * P) ** .5)  # sharp, so that the loss is about the answers
    first = softmax(m.run(some), truth, scale, zero)
    versions = repair(m, some, truth, scale, live, price=1e-6)
    last = softmax(m.rerun(live), truth, scale, zero)
    direct, nats = relays.plain(m, truth, scale)
    assert abs(direct - last) < 1e-3 * max(1, direct) and abs(nats - m.description(live)) < 1e-6 * (1 + nats)
    assert versions and last < first / 2, (first, last)
    print(f'gate search: gates {gates} differ, versions of {versions} bring the loss from {first:.2f} to {last:.2f}, equal to a direct evaluation')

    # 6. a planted region is found, and none where there is none
    store = {}
    table, m = pairs(old), translator(Z, 160, region, 'bits')
    source, no = draw_rule('random', 5)
    for b, e in ((9, 21), (12, P), (0, 14)):
        r = (np.arange(P) >= b) & (np.arange(P) < e)
        assert find(old, change(new, r, source, no), table, None, m.cost * d, store)[0] == (b, e), (b, e)
    assert find(old, new, table, None, m.cost * d, store)[0] is None
    print('regions 9:21, 12:33 and 0:14 are found, and none when nothing changed')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--rule', default='random', choices=['turns', 'random'])
    p.add_argument('--rules', type=int, nargs='*', default=[1])
    p.add_argument('--region', type=int, nargs=2, default=[16, 33])
    p.add_argument('--examples', type=int, nargs='*', default=[50, 200, 1000])
    p.add_argument('--draws', type=int, default=1, help='other new curves every time, as many as there are')
    p.add_argument('--each', action='store_true', help='print every draw')
    p.add_argument('--find', action='store_true', help='the region is not told')
    p.add_argument('--replaced', type=int, default=0, help='gates that really differ in the region')
    p.add_argument('--method', nargs='*', default=['match'], choices=['flips', 'together', 'match', 'far', 'free', 'once', 'words'])
    p.add_argument('--unlabelled', action='store_true', help='free: the image too without labels')
    p.add_argument('--price', type=float, default=1.)
    p.add_argument('--sweeps', type=int, default=3)
    p.add_argument('--starts', type=int, default=8)
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--learned', type=int, default=8000, help='old curves the circuit is learned from')
    p.add_argument('--gates', type=int, default=512)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    check() if a.mode == 'check' else run(a)
