"""
Regions that are proposed and judged while learning. One circuit goes on learning as curves arrive, `--block` at a time:
  pay      the main circuit, and a candidate if there is one, predict the labels of the new curves, which nobody has learned from
  decide   the candidate takes over, is dropped, or goes on
  propose  if there is no candidate: a copy of the main circuit in which one zone is divided (or two are one). Its versions
           start equal. Where to divide comes from the gradients (known_structure.divide), so only from curves already paid for
  learn    both on all curves so far, the same number of steps
The candidate takes over when it has saved more than 3 + ln(k (k + 1)) nats since it was made, k = number of the trial. If the candidate
predicts no better than the main circuit, whatever was seen before, the chance that this ever happens is below exp(-3) / (k (k + 1)),
below 5% over all trials together (exp of the saving is a martingale at best). No price for gates, versions or borders.
What the main circuit pays is a prequential code for the labels.

  python found.py check
  python found.py run --task aba --method found --data 7 --seed 1
methods: found; known = found, but judged on curves already learned from (as many, drawn at random); one = never divided; told = true regions from the start;
true, false = the true regions or those with borders in the wrong place are proposed, until accepted, and positions do not move;
blank = the candidate is a copy without a new division, so that only the luck of learning differs
"""
import argparse
import sys
import time

import numpy as np

import prequential as q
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


def learn(m, X, y, rng, steps, G, pick=8, wires=128, inputs=.5, sharp=1.4, tries=2):
    """prequential.learn without a price. G (positions, positions) collects how alike the gradients of positions are; tries: positions that try another zone"""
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
        if m.R > 1:
            for p in rng.integers(0, P, tries):
                was, to = m.zone[p], rng.integers(m.R - 1)
                to += to >= was
                if (m.zone == was).sum() == 1:
                    continue  # a zone does not vanish here, only by a trial
                m.zone[p] = to
                m.sync()
                now = objective()
                if now < before - .1:
                    before = now
                else:
                    m.zone[p] = was
                    m.sync()
    m.rerun(live)
    return m


def propose(m, G, k):
    """Another division. By turns the clearest cut of a zone in two, and two zones as one (pairs in turn)"""
    if m.R > 1 and (k % 2 == 0 or m.R == m.most):
        pairs = [(i, j) for i in range(m.R) for j in range(i)]
        i, j = pairs[(k // 2) % len(pairs)]
        zone = m.zone.copy()
        zone[zone == i] = j
        return zone, 'join'
    cuts = [ks.divide(G, np.flatnonzero(m.zone == z)) for z in range(m.R) if (m.zone == z).sum() >= 6]
    cuts = [(clear, new) for new, clear, _ in cuts if len(new)]
    if not cuts:
        return None, ''
    zone = m.zone.copy()
    zone[max(cuts, key=lambda c: c[0])[1]] = m.R
    return zone, 'cut'


def run(a, quiet=False):
    begin = time.perf_counter()
    W, y, Wt, yt, region = q.prepare(a)
    rng, k, log = np.random.default_rng(a.seed), 0, []
    zone = region if a.method == 'told' else np.zeros(P, int)
    m = ks.Zones(len(W), J, a.gates // 4, 4, rng, 5)
    m.zone, m.R = zone.copy(), int(zone.max()) + 1
    G, trial = np.zeros((P, P)), None
    tries = 2 if a.method in ('found', 'known') else 0
    learn(m, W[:, :a.begin], y[:a.begin], rng, a.steps0, G, a.pick, tries=tries)
    unit, mix, total = 1 / (m.c.votes * P) ** .5, q.Mixture(), a.begin * np.log(J)
    for n in range(a.begin, a.examples, a.block):
        new = np.arange(n, n + a.block)
        paid = mix.pay(m.run(W[:, new]) * unit, y[new]).sum()
        total += paid
        if trial:
            if a.method == 'known':
                old = np.random.default_rng([a.seed, n, 9]).choice(n, a.block, replace=False)
                here = trial['main'].pay(m.run(W[:, old]) * unit, y[old]).sum() - trial['mix'].pay(trial['m'].run(W[:, old]) * unit, y[old]).sum()
            else:
                here = paid - trial['mix'].pay(trial['m'].run(W[:, new]) * unit, y[new]).sum()
            trial['saved'] += here
            trial['age'] += 1
            need = 3 + np.log(k * (k + 1))
            if trial['saved'] > need or trial['saved'] < -10 or trial['age'] >= a.patience:
                good = trial['saved'] > need
                log.append(f'{n + a.block} {trial["kind"]} {ks.by_first(trial["m"].zone)} made at {trial["at"]} saved {trial["saved"]:.0f} {"YES" if good else "no"} agree {ks.rand_index(trial["m"].zone, region):.2f}')
                if good:
                    m, mix = trial['m'], trial['mix']
                    if a.method == 'known':
                        mix = q.Mixture()
                    G[:] = 0
                trial = None
        if trial is None and a.method not in ('one', 'told') and G.any() and n + a.block < a.examples:
            if a.method in ('found', 'known'):
                zone, kind = propose(m, G, k + 1)
            elif a.method == 'blank':
                zone, kind = m.zone, 'copy'
            else:
                zone, kind = (region if a.method == 'true' else q.wrong_map(region, a.seed)) if m.R == 1 else None, a.method
            if zone is not None:
                k += 1
                other = q.Mixture()
                other.w = mix.w.copy()
                trial = dict(m=copy(m, zone), mix=other, saved=0., age=0, at=n + a.block, kind=kind, rng=np.random.default_rng([a.seed, k, 3]))
                if a.method == 'known':
                    trial['main'] = q.Mixture()
                    trial['main'].w = mix.w.copy()
        seen = n + a.block
        learn(m, W[:, :seen], y[:seen], rng, a.steps, G, a.pick, tries=tries)
        if trial:
            learn(trial['m'], W[:, :seen], y[:seen], trial['rng'], a.steps, None, a.pick, tries=tries)
    test = 100 * float((m.run(Wt).argmax(0) != yt).mean())
    if quiet:
        return m, total, log
    print(f'{a.task} {a.method} data {a.data} seed {a.seed} block {a.block} steps {a.steps0}+{a.steps} gates {a.gates}', f'paid {total:.0f} test {test:.1f} zones {len(np.unique(m.zone))} agree {ks.rand_index(m.zone, region):.2f}', f'true {ks.by_first(region)} end {ks.by_first(m.zone)}', *log, f'{time.perf_counter() - begin:.0f} s', sep=' | ', flush=True)


def check():
    rng = np.random.default_rng(0)
    X, y = rng.integers(0, 2, (608, 80, P)).astype(np.uint8), rng.integers(0, J, 80)
    m = ks.Zones(608, J, 64, 4, np.random.default_rng(1), 5)
    G = np.zeros((P, P))
    learn(m, X, y, np.random.default_rng(1), 40, G)
    two = ks.Zones(608, J, 64, 4, np.random.default_rng(1), 5)  # one zone: change for change what prequential.learn does
    start = two.run(X).copy()
    q.learn(two, X, y, np.random.default_rng(1), 40)
    assert (two.run(X) != start).any()
    assert all((u[0] == v[0]).all() for u, v in zip(m.Z, two.Z)) and np.allclose(G, G.T) and G.any()
    zone, kind = propose(m, G, 1)
    assert kind == 'cut' and len(set(zone)) == 2
    kept = m.run(X).copy()
    c = copy(m, zone)  # a cut changes nothing until the versions differ, and learning the copy leaves the main circuit alone
    assert (c.run(X) == kept).all() and c.R == 2
    learn(c, X, y, np.random.default_rng(2), 40, None)
    assert (c.count(c.S) == c.run(X)).all() and (m.run(X) == kept).all() and not (c.run(X) == kept).all()
    assert all((c.A[p] == c.Z[0][c.zone[p]]).all() for p in range(P))
    zone, kind = propose(c, G, 2)
    j = copy(c, zone)
    assert kind == 'join' and j.R == 1 and not (j.zone).any()
    # a candidate that is worse on every label never takes over, and the bound holds for coin tosses: savings of a fair bet
    r, late = np.random.default_rng(3), 0
    for _ in range(4000):
        p = r.choice([.3, .7], 200)  # the main circuit says 1/2 and is right about the world, the candidate says p
        x = r.random(200) < .5
        late += np.cumsum(np.log(np.where(x, p, 1 - p) / .5)).max() > 3
    assert late / 4000 < np.exp(-3) + .01, late
    print('copies are equal until they learn, the main circuit is untouched by a trial, one zone learns as in prequential.py, the bound on false changes holds in a game of chance')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'run'])
    p.add_argument('--task', default='aba', choices=['one', 'border', 'three', 'aba', 'detail'])
    p.add_argument('--method', default='found', choices=['found', 'known', 'one', 'told', 'true', 'false', 'blank'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--seed', type=int, default=1, help='of the order, the circuit and the borders')
    p.add_argument('--examples', type=int, default=2000)
    p.add_argument('--begin', type=int, default=200)
    p.add_argument('--block', type=int, default=100)
    p.add_argument('--steps0', type=int, default=300)
    p.add_argument('--steps', type=int, default=60)
    p.add_argument('--patience', type=int, default=8, help='blocks after which a trial ends undecided')
    p.add_argument('--gates', type=int, default=1024)
    p.add_argument('--pick', type=int, default=8)
    a = p.parse_args()
    a.order = a.seed
    check() if a.mode == 'check' else run(a)
