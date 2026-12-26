"""
One circuit learns on as curves arrive, and its regions are found and judged without a second learning run.

For every block of new curves, before it is learned from, and for `many` gates at work: the curves already known choose the best change
of the gate (one wire, the table), once for a group of positions together and once for each part of it. The new curves then say, curve by
curve, how much more (nats, all else in the circuit as it is) the parts' own changes save than the common one. Added up over the gates this
is one number per curve; z = sum over the curves since the last change of regions / its standard error. Curves are independent, gates are not.
  cut   a zone is divided, as the gradients propose, once z > sure
  move  a position goes to another zone once that zone's circuit, as it is, predicts the new curves better there: z > sure. Nothing is
        chosen on known curves, because gates adapted to a wrong border confirm it there
  join  two zones become one once z < -sure, where the gates' present versions are compared with one of the two for both zones (whichever
        suits the known curves; no new wire, that would be a step of learning for one side only)
No price in nats, no copies, and luck of learning cannot win because nothing is learned in between.

  python zones_online.py check
  python zones_online.py run --task aba --data 7 --seed 1
"""
import argparse
import time
from collections import defaultdict

import numpy as np

import prequential as q  # first: it finds the folder of the others
import known_structure as ks
import discover_sharing as ds
from shared_scaling import effects, softmax

P, J = ks.P, 10


def copy(m, zone=None):
    """The same circuit, with room for five zones and, if given, another division: new zones get the versions of the old"""
    new = ks.Zones.__new__(ks.Zones)
    new.__dict__.update(m.__dict__)
    new.A, new.B, new.T, new.Z = m.A.copy(), m.B.copy(), m.T.copy(), [w.copy() for w in m.Z]
    new.V = new.S = new.was = None
    new.zone = m.zone.copy()
    if zone is not None:
        names = list(dict.fromkeys(zone))
        first = [int(np.flatnonzero(zone == z)[0]) for z in names]
        new.Z = [np.repeat(w[m.zone[first[:1]]], m.most, 0) for w in m.Z]
        for i, p in enumerate(first):
            for u, w in zip(new.Z, m.Z):
                u[i] = w[m.zone[p]]
        new.zone = np.array([names.index(z) for z in zone])
        new.R = len(names)
    new.sync()
    return new


def learn(m, X, y, rng, steps, G, pick=8, wires=128, inputs=.5, sharp=1.4):
    """prequential.learn without a price. G (positions, positions) collects how alike the gradients of positions are"""
    c, E = m.c, X.shape[1]
    d, at, K = c.d, c.at, c.K
    live, prob = np.zeros((P, at[-1]), bool), np.zeros((J, E), np.float32)
    D, moved, queue, shift = np.zeros((1, at[-1], E), np.uint8), np.zeros((1, at[-1]), np.uint8), np.zeros((1, at[-1]), np.int64), np.zeros((1, J, E), np.int16)
    e_all, scale = np.zeros((K, E), np.float32), np.float32(sharp / (c.votes * P) ** .5)
    m.sync()
    m.run(X)

    def draw(below, size):
        gates = (rng.random(size) >= inputs) & (np.asarray(below) > d)
        return np.where(gates, rng.integers(d, np.maximum(below, d + 1), size), rng.integers(0, d, size))
    objective = lambda: softmax(m.rerun(live), y, scale, prob)
    for step in range(steps):
        m.look(live)
        dead = np.flatnonzero(~live[:, d:].any(0))
        m.Z[0][:, dead], m.Z[1][:, dead], m.Z[2][:, dead] = draw(c.below[dead], len(dead)), draw(c.below[dead], len(dead)), rng.integers(1, 15, len(dead))
        m.sync()
        before = objective()
        gates = np.flatnonzero(live[:, d:].any(0))
        gates = rng.choice(gates, min(pick, len(gates)), replace=False)
        e_at = np.zeros((P, len(gates), E), np.float32)
        for p in range(P):
            todo = np.zeros(at[-1], bool)
            todo[d + gates] = live[p, d + gates]
            effects(d, at, m.A[p], m.B[p], m.T[p], m.V[p], live[p], todo, c.votes, 1, prob, y, scale, D, moved, queue, shift, e_all)
            e_at[p] = e_all[gates]
        plans = []
        for i, g in enumerate(gates):
            side = rng.integers(2)
            W, O = (m.Z[0], m.Z[1]) if side == 0 else (m.Z[1], m.Z[0])
            work = np.flatnonzero(live[:, d + g])
            zones = list(np.unique(m.zone[work]))
            others, cand = np.unique(O[zones, g]), np.concatenate([np.unique(W[zones, g]), draw(c.below[g], wires)])
            F = {z: np.zeros((len(others), len(cand), 4), np.float32) for z in zones}
            for k, o in enumerate(others):
                Q = np.stack([ds.quadrants(m.V[p], cand, m.V[p][o], e_at[p, i]) for p in work])
                for z in zones:
                    mine = m.zone[work] == z
                    F[z][k] = Q[mine].sum(0)
                    if G is not None and O[z, g] == o:
                        f = Q[mine].reshape(mine.sum(), -1)
                        S, at_z = f @ f.T, work[mine]
                        G[np.ix_(at_z, at_z)] += S / max(np.trace(S), 1e-9)
            groups, best = {}, (-np.inf, None)
            for part in ks.partitions(zones):
                value = -1e-6 * m.word[g] * (len(part) - 1)
                for group in part:
                    group = tuple(sorted(group))
                    if group not in groups:
                        U = sum(F[z] for z in group) @ ds.TABLES
                        w = np.unravel_index(U.argmax(), U.shape)
                        groups[group] = U[w], others[w[0]], cand[w[1]], w[2]
                    value += groups[group][0]
                if value > best[0]:
                    best = value, part
            plans.append((g, side, [(group, *groups[tuple(sorted(group))][1:]) for group in best[1]]))

        def attempt(some):
            nonlocal before
            old = [w.copy() for w in m.Z]
            for g, side, versions in some:
                for group, o, wire, table in versions:
                    m.Z[side][group, g], m.Z[1 - side][group, g], m.Z[2][group, g] = wire, o, table if side == 0 else ds.swap(table)
            m.sync()
            now = objective()
            if now <= before + 1e-3:
                before = now
                return True
            m.Z = old
            m.sync()
            return False
        if not attempt(plans):
            for plan in plans:
                attempt([plan])
    m.rerun(live)
    return m


def errors(m, X, y, gates):
    """loss with output 0 minus loss with output 1 for every position, gate, curve; and the signals"""
    c, E = m.c, X.shape[1]; d, at = c.d, c.at
    live, prob, scale = np.zeros((P, at[-1]), bool), np.zeros((J, E), np.float32), np.float32(1.4/(c.votes*P)**.5)
    D, moved, queue, shift = np.zeros((1, at[-1], E), np.uint8), np.zeros((1, at[-1]), np.uint8), np.zeros((1, at[-1]), np.int64), np.zeros((1, J, E), np.int16)
    m.run(X); m.look(live); softmax(m.count(m.S), y, scale, prob)
    e, out = np.zeros((c.K, E), np.float32), np.zeros((P, len(gates), E), np.float32)
    for p in range(P):
        todo = np.zeros(at[-1], bool); todo[d + gates] = live[p, d + gates]
        effects(d, at, m.A[p], m.B[p], m.T[p], m.V[p], live[p], todo, c.votes, 1, prob, y, scale, D, moved, queue, shift, e)
        out[p] = e[gates]
        out[p][~live[p, d + gates]] = 0
    return out, m.V, live



def judge(m, X, y, Xn, yn, cuts, rng, many=64, wires=128):
    """Gains per new curve: {('cut', zone)}: parts of cuts[zone] over the zone, {('join', i, j)}: present versions over a common one"""
    c, d, E = m.c, m.c.d, len(yn)
    live = np.zeros((P, c.at[-1]), bool)
    m.run(X)
    m.look(live)
    gates = np.flatnonzero(live[:, d:].any(0))
    first = rng.choice(gates, min(many, len(gates)), replace=False)
    differ = {}  # gates that have different versions in two zones
    for v in range(m.R):
        for u in range(v + 1, m.R):
            use = live[m.zone == v][:, d + gates].any(0) & live[m.zone == u][:, d + gates].any(0) & np.logical_or.reduce([w[v, gates] != w[u, gates] for w in m.Z])
            differ[v, u] = set(rng.choice(gates[use], min(many, use.sum()), replace=False)) if use.any() else set()
    gates = np.array([*first, *sorted(set().union(*differ.values()) - set(first))])
    e, V, live = errors(m, X, y, gates)
    en, Vn, _ = errors(m, Xn, yn, gates)
    out = defaultdict(lambda: np.zeros(E))
    for i, g in enumerate(gates):
        W, O = (m.Z[0], m.Z[1]) if rng.integers(2) else (m.Z[1], m.Z[0])
        work = np.flatnonzero(live[:, d + g])
        zone, below = m.zone[work], c.below[g]
        zones = np.unique(zone)
        others = np.unique(O[zones, g])
        cand = np.concatenate([np.unique(W[zones, g]), np.where((rng.random(wires) >= .5) & (below > d), rng.integers(d, max(below, d + 1), wires), rng.integers(0, d, wires))])
        F = np.stack([np.stack([ds.quadrants(V[p], cand, V[p][o], e[p, i]) for o in others]) for p in work]) @ ds.TABLES
        best = lambda U: np.unravel_index(U.argmax(), U.shape)

        def gain(rows, change):
            k, w, t = change
            return sum(en[p, i] * (int(t) >> (Vn[p][cand[w]].astype(int) + 2 * Vn[p][others[k]]) & 1) for p in work[rows])

        def undo(g, i, places, versions):
            out = {}
            for z in versions:
                A, B, T = (int(w[z, g]) for w in m.Z)
                on = lambda V, p, A=A, B=B, T=T: T >> (V[p][A].astype(int) + 2 * V[p][B]) & 1
                out[z] = sum(float((e[p, i] * on(V, p)).sum()) for p in places), on
            on = max(out.values(), key=lambda o: o[0])[1]
            return sum(en[p, i] * (Vn[p][d + g].astype(int) - on(Vn, p)) for p in places)
        whole = {z: F[zone == z].sum(0) for z in zones}
        own = {z: best(whole[z]) for z in zones}
        for z in zones:
            a = (zone == z) & np.isin(work, cuts.get(z, []))
            b = (zone == z) & ~a
            if i < len(first) and a.any() and b.any():
                out['cut', z] += gain(a, best(F[a].sum(0))) + gain(b, best(F[b].sum(0))) - gain(zone == z, own[z])
        for k, u in enumerate(zones):
            for v in zones[:k]:
                if g in differ[v, u]:
                    pair = (zone == u) | (zone == v)
                    out['join', v, u] += undo(g, i, work[pair], (v, u))
    return dict(out)


def shifts(m, X, y):
    """{('move', p, z)}: nats per curve that are saved if position p takes the versions of zone z, all else as it is"""
    c = m.c
    unit = 1.4 / (c.votes * P) ** .5

    def nats(N):
        L = N * unit
        L = L - L.max(0)
        return np.log(np.exp(L).sum(0)) - L[y, np.arange(len(y))]
    N = m.run(X)
    now, out, V, S = nats(N), {}, np.zeros((c.at[-1], len(y)), np.uint8), np.zeros((J, len(y)), np.int16)
    for p in range(P):
        for z in np.unique(m.zone):
            if z != m.zone[p] and (m.zone == m.zone[p]).sum() > 1:
                V[:c.d], S[:] = X[:, :, p], 0
                ds.forward(c.d, c.at, *(w[z] for w in m.Z), V, c.votes, S)
                out['move', p, z] = now - nats(N - m.S[p] + S)
    return out


def run(a):
    begin = time.perf_counter()
    W, y, Wt, yt, region = q.prepare(a)
    rng, G, log = np.random.default_rng(a.seed), np.zeros((P, P)), []
    m = ks.Zones(len(W), J, a.gates // 4, 4, rng, 5)
    learn(m, W[:, :a.begin], y[:a.begin], rng, a.steps0, G, a.pick)
    unit, mix, total = 1 / (m.c.votes * P) ** .5, q.Mixture(), a.begin * np.log(J)
    S, late, spent = {}, 0., 0.
    for n in range(a.begin, a.examples, a.block):
        end = n + a.block
        paid = mix.pay(m.run(W[:, n:end]) * unit, y[n:end]).sum()
        total += paid
        late += paid * (n >= a.examples // 2)
        t = time.perf_counter()
        cuts = {}
        if m.R < m.most:
            for z in range(m.R):
                if (m.zone == z).sum() >= 6:
                    cuts[z] = ks.divide(G, np.flatnonzero(m.zone == z))[0]
        found = judge(m, W[:, :n], y[:n], W[:, n:end], y[n:end], cuts, np.random.default_rng([a.seed, n, 7]), a.many, a.wires)
        found.update(shifts(m, W[:, n:end], y[n:end]))
        for u in range(m.R):  # zones without any difference have shown nothing
            for v in range(u + 1, m.R):
                found.setdefault(('join', u, v), np.zeros(a.block))
        for k, x in found.items():
            s = S.setdefault(k, [0., 0., 0])
            s[0], s[1], s[2] = s[0] + x.sum(), s[1] + len(x) * x.var(), s[2] + 1
        z = {k: s[0] / (s[1] + 1e-9) ** .5 for k, s in S.items()}
        zone, what = m.zone.copy(), None
        if a.show:
            print(end, ks.by_first(m.zone), 'paid', round(paid), *[f'{k} {v:.1f}' + (' ' + ks.by_first(np.isin(np.arange(P), cuts[k[1]]).astype(int)) if k[0] == 'cut' and k[1] in cuts else '') for k, v in z.items() if k[0] != 'move'], 'moves', *[f'{k[1]}>{k[2]} {v:.1f}' for k, v in z.items() if k[0] == 'move' and v > 1.5], flush=True)
        joins = [(v, k) for k, v in z.items() if k[0] == 'join' and v < -a.sure]
        moves = [(v, k) for k, v in z.items() if k[0] == 'move' and v > a.sure]
        splits = [(v, k) for k, v in z.items() if k[0] == 'cut' and v > a.sure and k[1] in cuts]
        if joins:
            v, what = min(joins)
            zone[zone == what[2]] = what[1]
        elif moves:  # all of them at once, each position to the zone that serves it best
            target = {}
            for v, k in sorted(moves):
                target[k[1]] = k[2]
            for p, to in target.items():
                zone[p] = to
            v, what = max(moves)[0], ('move', *target)
        elif splits:
            v, what = max(splits)
            zone[cuts[what[1]]] = m.R
        if what and (zone != m.zone).any():
            m = copy(m, zone)
            G[:] = 0
            S = {} if what[0] != 'move' else {k: s for k, s in S.items() if k[0] == 'join'}
            log.append(f'{end} {" ".join(map(str, what))} z {v:.1f} {ks.by_first(m.zone)} agree {ks.rand_index(m.zone, region):.2f}')
        spent += time.perf_counter() - t
        learn(m, W[:, :end], y[:end], rng, a.steps, G, a.pick)
    test = 100 * float((m.run(Wt).argmax(0) != yt).mean())
    print(f'{a.task} zones_online data {a.data} seed {a.seed} block {a.block} steps {a.steps0}+{a.steps} gates {a.gates} sure {a.sure:g} many {a.many} wires {a.wires}', f'paid {total:.0f} test {test:.1f} zones {len(np.unique(m.zone))} agree {ks.rand_index(m.zone, region):.2f} late {late:.0f}', f'true {ks.by_first(region)} end {ks.by_first(m.zone)}', *log, f'judging {spent:.0f} of {time.perf_counter() - begin:.0f} s', sep=' | ', flush=True)


def check():
    rng = np.random.default_rng(0)
    X, y = rng.integers(0, 2, (608, 120, P)).astype(np.uint8), rng.integers(0, J, 120)
    Xn, yn = rng.integers(0, 2, (608, 400, P)).astype(np.uint8), rng.integers(0, J, 400)
    m = ks.Zones(608, J, 64, 4, np.random.default_rng(1), 5)
    learn(m, X, y, np.random.default_rng(1), 40, None)
    zone = (np.arange(P) >= 16).astype(int)
    m2 = copy(m, zone)
    learn(m2, X, y, np.random.default_rng(2), 20, None)
    before = [w.copy() for w in m2.Z]
    known = judge(m2, X, y, X, y, {0: np.arange(8), 1: np.arange(16, 24)}, np.random.default_rng(3), 32)
    fresh = judge(m2, X, y, Xn, yn, {0: np.arange(8), 1: np.arange(16, 24)}, np.random.default_rng(3), 32)
    assert all((u == v).all() for u, v in zip(before, m2.Z))  # judging changes nothing
    assert {('cut', 0), ('cut', 1), ('join', 0, 1)} <= set(known) and not any(k[0] == 'move' for k in known)
    # on the curves that chose the changes, separate ones cannot be worse; on noise nobody has seen they are
    assert all(v.sum() > 0 for k, v in known.items() if k[0] == 'cut') and all(v.sum() < 0 for k, v in fresh.items() if k[0] == 'cut')
    # the join: on the curves that chose, one version for both zones gains at most what the better of the two gives, counted here from the circuit itself
    same = copy(m2, zone)
    for w in same.Z:
        w[1] = w[0]
    same.sync()
    assert not any(k[0] == 'join' for k in judge(same, X, y, Xn, yn, {}, np.random.default_rng(3), 32))  # equal versions say nothing
    two = copy(m, zone)
    live = np.zeros((P, two.c.at[-1]), bool)
    two.run(X)
    two.look(live)
    g = int(np.flatnonzero(live[:, two.c.d:].all(0))[0])
    two.Z[2][1, g] = 15 - two.Z[2][1, g]
    two.sync()
    e, V, live = errors(two, X, y, np.array([g]))
    out = (two.Z[2][0, g] >> (V[:, two.Z[0][0, g]].astype(int) + 2 * V[:, two.Z[1][0, g]]) & 1)
    v0 = sum((e[p, 0] * out[p]).sum() for p in range(P))
    v1 = sum((e[p, 0] * (1 - out[p])).sum() for p in range(P))
    here = sum((e[p, 0] * V[p][two.c.d + g]).sum() for p in range(P))
    assert abs(judge(two, X, y, X, y, {}, np.random.default_rng(3), 32)['join', 0, 1].sum() - (here - max(v0, v1))) < .05
    # a move: the same as really moving the position
    scale, prob = np.float32(1.4 / (m.c.votes * P) ** .5), np.zeros((J, 400), np.float32)
    saved, old = shifts(m2, Xn, yn), softmax(m2.run(Xn), yn, scale, prob)
    for p in (3, 16, 30):
        there = zone.copy()
        there[p] = 1 - there[p]
        m3 = copy(m2)
        m3.zone = there
        m3.sync()
        assert abs(saved['move', p, there[p]].sum() - (old - softmax(m3.run(Xn), yn, scale, prob))) < .05
    # a gain is what the sum of errors says: one gate changed by hand at one position changes the loss by exactly that
    e, V, live = errors(m, Xn, yn, np.arange(m.c.K))
    p, g = next((p, g) for g in range(m.c.K) for p in range(P) if live[p, m.c.d + g] and abs(e[p, g]).max() > .01)
    scale, prob = np.float32(1.4 / (m.c.votes * P) ** .5), np.zeros((J, 400), np.float32)
    losses = []
    for t in (0, 15):
        m.T[p, g] = t
        losses.append(softmax(m.run(Xn), yn, scale, prob))
    assert abs((losses[0] - losses[1]) - e[p, g].sum()) < .05, (losses, e[p, g].sum())
    print('judging leaves the circuit alone, separate changes win on the curves that chose them and lose on fresh noise, a move counts what really moving costs, the errors are those of a real change')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'run'])
    p.add_argument('--task', default='aba', choices=['one', 'border', 'three', 'aba', 'detail'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--seed', type=int, default=1, help='of the order, the circuit and the borders')
    p.add_argument('--examples', type=int, default=2000)
    p.add_argument('--begin', type=int, default=200)
    p.add_argument('--block', type=int, default=100)
    p.add_argument('--steps0', type=int, default=300)
    p.add_argument('--steps', type=int, default=60)
    p.add_argument('--sure', type=float, default=3.)
    p.add_argument('--show', type=int, default=0)
    p.add_argument('--many', type=int, default=256)
    p.add_argument('--wires', type=int, default=128, help='new wires that a judged change may choose from')
    p.add_argument('--gates', type=int, default=1024)
    p.add_argument('--pick', type=int, default=8)
    a = p.parse_args()
    a.order = a.seed
    check() if a.mode == 'check' else run(a)
