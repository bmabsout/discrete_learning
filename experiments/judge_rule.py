"""
Version D: structure is judged on NEW curves, by the circuit as it is, without a second circuit that learns beside it.

The curves arrive in blocks: 125 known at first, then 1.41 times as many, and so on. In every block the circuit learns --each
steps from the known curves. Then it predicts the next block, and the labels of this block, not yet learned from, judge the structure:

  LESS    a zone takes over the present versions and settings of another one, a position at a border goes to the zone on the other
          side. Nothing learns for this. It is done if it is not worse on the new curves: loss + code of the structure goes down.
  MORE    a run of positions gets a zone of its own. The gradients on the known curves propose up to --runs runs. For --gates-asked
          gates the known curves choose the best change for the whole zone, and the best one for the run and for the rest apart. The
          new curves say what the changes apart save beyond the common one, to first order: over all gates one number for every curve.
          Every run once proposed is asked again in every block, and its numbers add up over all new curves, until the zones change.
          It is accepted if the sum is more than --sure standard errors above zero, the best run of a block only.
          A run that would join another zone and so add borders saves really: the same threshold.
  A new zone starts as a plain copy and with the setting that fits best (one_rule.py). Both learn through the next block, the one that
  predicts it better stays. (After the last block: the one with the lower loss + code on the known curves.)

What adds structure has to be shown, what does not need only be better. This is a rule for structure. Gates, and settings of single
units, change on the known curves as in the other methods. Gates and versions have no price, the structure has its code of one_rule.py.

  python judge_rule.py check
  python judge_rule.py learn --task aba --seed 1
"""
import argparse
import time

import numpy as np

import discover_sharing as ds
import known_structure as ks
import one_rule as o
from predict_rule import All, Free, best_setting, changed, ends
from prequential import Mixture
from shared_scaling import effects

P = o.P


class Steps(All):
    """Learning: gates and settings of units, but no positions at a border"""

    def border(self, judge):
        pass


class Judge(All):
    """The circuit m on curves it has not learned from. After m.run on them"""

    def __init__(self, m, X, y, rng, scale):
        m.run(X)
        super().__init__(m, y, rng, np.zeros(len(y), int), scale)
        self.evaluate()

    def save(self, change):
        """Nats saved for every curve if the zones change, and the growth of the code. The change stays until `undo`"""
        self.old, loss, length = (self.m.state(), self.loss, self.length), self.loss, self.length
        change()
        self.m.sync()
        self.evaluate()
        return loss - self.loss, self.length - length

    def undo(self):
        state, self.loss, self.length = self.old
        self.m.back(state)

    def less(self):
        """Zones that vanish, then positions at borders. Returns what was done"""
        m, done = self.m, []
        while len(zones := np.unique(m.zone)) > 1:
            found = []
            for a in zones:
                for b in zones:
                    if a != b:
                        def change():
                            m.zone[m.zone == a] = b
                        save, grow = self.save(change)
                        self.undo()
                        found.append((save.sum() - grow, a, b))
            worth, a, b = max(found)
            if worth <= 0:
                done.append(f'zone {a} into {b} costs {-worth:.0f}')
                break
            self.save(lambda: m.zone.__setitem__(m.zone == a, b))
            done.append(f'zone {a} INTO {b} worth {worth:.0f}')
        for b in np.flatnonzero(np.diff(m.zone)):
            for step in (-1, 1):  # the border goes left, or right, as long as this pays
                at, moved = b, 0
                while 0 <= at < P - 1 and m.zone[at] != m.zone[at + 1]:
                    p, q = (at, at + 1) if step < 0 else (at + 1, at)
                    save, grow = self.save(lambda: m.zone.__setitem__(p, m.zone[q]))
                    if save.sum() - grow <= 0:
                        self.undo()
                        break
                    at, moved = at + step, moved + step
                if moved:
                    done.append(f'border {b} moves {moved:+d}')
                    break
        return done

    def flips(self, gates):
        """What an output 1 of every gate saves against 0, at every position and for every curve, to first order over positions"""
        m, c, d = self.m, self.m.c, self.m.d
        e = np.zeros((P, len(gates), len(self.y)), np.float32)
        for p in range(P):
            todo = np.zeros(c.at[-1], bool)
            todo[d + gates] = self.live[p, d + gates]
            effects(d, c.at, m.A[p], m.B[p], m.T[p], m.V[p], self.live[p], todo, c.votes, 1, self.prob, self.y, self.scale, *self.space, self.q)
            e[p] = self.q[gates]
            e[p, ~todo[d + gates]] = 0
        return e


def apart(m, known, new, scale, rng, runs, asked, wires=128):
    """For every run (first, end) inside a zone: what changes apart save beyond a common one, on every new curve. m is left on the new curves"""
    a, d = Judge(m, *known, rng, scale), m.d
    gates = np.flatnonzero(a.live[:, d:].any(0))
    gates = rng.choice(gates, min(asked, len(gates)), replace=False)
    e, sides = a.flips(gates), rng.integers(2, size=len(gates))
    more = [a.draw(m.c.below[g], wires) for g in gates]
    zones = np.unique([m.zone[i] for i, _ in runs])
    cand = {(z, i): np.concatenate([m.Z[sides[i]][[z], g], more[i]]) for z in zones for i, g in enumerate(gates)}
    F = {}
    for p in np.flatnonzero(np.isin(m.zone, zones)):
        for i, g in enumerate(gates):
            if a.live[p, d + g]:
                F[p, i] = ds.quadrants(m.V[p], cand[m.zone[p], i], m.V[p][m.Z[1 - sides[i]][m.zone[p], g]], e[p, i])
    plans = []
    for first, end in runs:
        z = m.zone[first]
        inside = [p for p in range(P) if first <= p < end]
        rest = [p for p in np.flatnonzero(m.zone == z) if not first <= p < end]
        for i in range(len(gates)):
            parts = [sum((F[p, i] for p in part if (p, i) in F), np.zeros((wires + 1, 4), np.float32)) @ ds.TABLES for part in (inside, rest)]
            best = [np.unravel_index(U.argmax(), U.shape) for U in (*parts, parts[0] + parts[1])]
            plans.append((inside, rest, z, i, best))
    b = Judge(m, *new, rng, scale)
    e, out = b.flips(gates), []
    for k in range(len(runs)):
        total = np.zeros(len(b.y))
        for inside, rest, z, i, best in plans[k * len(gates):(k + 1) * len(gates)]:
            for part, own in ((inside, best[0]), (rest, best[1])):
                if own != best[2]:
                    for p in part:
                        if b.live[p, d + gates[i]]:
                            other = m.V[p][m.Z[1 - sides[i]][z, gates[i]]]
                            x, y = (w[1] >> (m.V[p][cand[z, i][w[0]]] + 2 * other) & 1 for w in (own, best[2]))
                            total += e[p, i] * (x.astype(np.float32) - y)
        out.append(total)
    return b, out


def sure(x, before=(0., 0.)):
    """(sum, its variance), those of earlier blocks added"""
    return before[0] + x.sum(), before[1] + x.var() * len(x)


def z_of(s):
    return s[0] / max(s[1], 1e-18) ** .5


def learn(m, X, y, rng, a):
    order = rng.permutation(len(y))
    X, y = np.ascontiguousarray(X[:, order]), y[order]
    scale, stops, history, paid = np.float32(1.4 / (m.c.votes * P) ** .5), ends(len(y)), [], 0.
    unit, spent, judging = (m.c.votes * P) ** .5, 0, 0.
    copies, mixture, asked, shape = [m], Mixture(), {}, None
    for n, new in zip(stops, stops[1:] + [None]):
        known = np.ascontiguousarray(X[:, :n]), y[:n]
        kept = []
        for c in copies:
            c.run(known[0])
            t = Steps(c, known[1], rng, np.zeros(n, int), scale, a.pick)
            t.evidence = o.Evidence(c.X)
            for _ in range(a.each):
                t.step()
            t.evaluate()
            kept.append(t)
        spent += a.each * len(copies)
        coming = np.ascontiguousarray(X[:, n:new]), y[n:new]
        nats, mixtures = [], []
        for c in copies:
            mixtures.append(Mixture())
            mixtures[-1].w = mixture.w.copy()
            nats.append(mixtures[-1].pay(c.run(coming[0]) / unit, coming[1]).sum())
        paid += nats[0]
        best = int(np.argmin(nats))
        words = [f'copy {nats[0]:.0f} setting {nats[1]:.0f}'] if len(copies) > 1 else []
        m, mixture, evidence = copies[best], mixtures[best], kept[best].evidence
        copies, start = [m], time.perf_counter()
        words += Judge(m, *coming, rng, scale).less()
        if shape != ks.by_first(m.zone):
            asked, shape = {}, ks.by_first(m.zone)
        ways, seen, zones = [], [(int(z), None, k) for z in range(m.most) for k in range(8)], np.unique(m.zone)
        while len(ways) < a.runs:
            _, way = evidence.birth(m, seen)
            if way is None:
                break
            seen += [way] if way[2] >= 8 else [way[:2] + (k,) for k in range(-1, 8)]
            ways.append(way)
        for w in ways:
            w = w if w[2] >= 8 else w[:2] + (-1,)
            asked.setdefault(w, (0., 0.))
        cuts, joins = [w for w in asked if w[2] < 8], [w for w in asked if w[2] >= 8]
        if cuts:
            judge, saved = apart(m, known, coming, scale, rng, [w[:2] for w in cuts], a.gates_asked)
            asked |= {w: sure(s, asked[w]) for s, w in zip(saved, cuts)}
        else:
            judge = Judge(m, *coming, rng, scale)
        for w in joins:
            save, grow = judge.save(lambda: changed(m, w, zones))
            judge.undo()
            asked[w] = sure(save - grow / len(save), asked[w])
        found = sorted(((z_of(x), w) for w, x in asked.items()), reverse=True)
        words += [f'{w[0]}-{w[1] - 1}' + (f' to zone {w[2] - 8}' if w[2] >= 8 else '') + f' z {z:.1f}' for z, w in found[:4]]
        z, way = max(found, default=(0, None))
        if z > a.sure:
            if way[2] >= 8:
                changed(m, way, zones)
            else:
                k = best_setting(evidence, m, *way[:2])
                copies = [m.twin(rng), m.twin(rng)]
                changed(copies[0], way[:2] + (-1,), zones)
                changed(copies[1], way[:2] + (k,), zones)
            words.append(f'ACCEPTED {way[0]}-{way[1] - 1}' + (f' to zone {way[2] - 8}' if way[2] >= 8 else f' setting {k}'))
        judging += time.perf_counter() - start
        history.append(f'{n} known, {new - n} new, {nats[best] / (new - n):.3f} nats each: ' + '; '.join(words) + ' | ' + ks.by_first(m.zone))
        if new == len(y):
            break
    ts = []
    for c in copies:  # two only if the last block accepted a zone
        c.run(X)
        ts.append(Steps(c, y, rng, np.zeros(len(y), int), scale, a.pick))
        for _ in range(a.each if len(copies) > 1 else 0):
            ts[-1].step()
        ts[-1].evaluate()
    t = min(ts, key=lambda t: t.loss.sum() + t.length)
    for _ in range(a.steps):
        t.step()
    t.evaluate()
    return t, history, paid, spent, judging


def run(a):
    W, y, Wt, yt = ks.bits(a.examples, a.data)
    region, rules = ks.regions(a.task, a.seed)
    W, Wt = np.ascontiguousarray(ks.apply(W, region, rules)), np.ascontiguousarray(ks.apply(Wt, region, rules))
    rng, start, cpu = np.random.default_rng(a.seed), time.perf_counter(), time.process_time()
    t, history, paid, spent, judging = learn(Free(len(W), 10, a.gates // 4, 4, rng, 6), W, y, rng, a)
    m, seconds, cpu = t.m, time.perf_counter() - start, time.process_time() - cpu
    v = ks.versions(m, t.live)
    count = np.array([len(np.unique(x[x >= 0])) for x in v.T])
    names, loss, length = ks.by_first(m.zone), t.loss.sum(), t.length
    used = {names[p]: np.bincount(m.unit[m.zone[p]], minlength=8).tolist() for p in range(P)}
    train, test = (100 * float((m.run(x).argmax(0) != z).mean()) for x, z in ((W, y), (Wt, yt)))
    print(f'{a.task} judge_rule data {a.data} seed {a.seed} | wrong: train {train:.1f}% test {test:.1f}% | loss {loss:.0f} | code of the structure {length:.0f} | labels paid while learning {paid:.0f}'
          f' | gates {(count > 0).sum()}, split {(count > 1).sum()} | zones {len(used)} agree {ks.rand_index(m.zone, region):.2f} | steps {spent}+{a.steps}, judging took {judging:.0f} s | processor {cpu:.0f} s | {seconds:.0f} s')
    print('true  ' + ks.by_first(region) + ' ' + ' '.join(rules))
    print('zones ' + names)
    for k, x in used.items():
        print(f'settings {k}: units with setting 0-7: {x}')
    for h in history:
        print('block ' + h)


def check():
    W, y, _, _ = ks.bits(500, 7)
    region, rules = ks.regions('aba', 1)
    W = np.ascontiguousarray(ks.apply(W, region, rules))
    rng = np.random.default_rng(1)
    m = Free(len(W), 10, 40, 4, rng, 6)
    scale = np.float32(1.4 / (m.c.votes * P) ** .5)
    known, new = (np.ascontiguousarray(W[:, :300]), y[:300]), (np.ascontiguousarray(W[:, 300:]), y[300:])
    m.run(known[0])
    t = Steps(m, known[1], rng, np.zeros(300, int), scale, 8)
    for _ in range(60):
        t.step()
    # `flips` against the real change of the loss when one gate at one position answers otherwise
    j = Judge(m, *new, rng, scale)
    gates = rng.choice(np.flatnonzero(j.live[:, m.d:].any(0)), 12, replace=False)
    e, real, said = j.flips(gates), [], []
    for i, g in enumerate(gates):
        for p in np.flatnonzero(j.live[:, m.d + g])[::8]:
            z = next(z for z in range(6) if z not in m.zone)

            def change():
                for w in m.Z:
                    w[z] = w[m.zone[p]]
                m.unit[z] = m.unit[m.zone[p]]
                m.zone[p] = z
                m.Z[2][z, g] = 15 - m.Z[2][z, g]
            was = m.V[p, m.d + g].astype(float)
            save, _ = j.save(change)
            j.undo()
            real.append(save), said.append(e[p, i] * (1 - 2 * was))
    real, said = np.concatenate(real), np.concatenate(said)
    print(f'flips of one gate at one position: said against real, correlation {np.corrcoef(real, said)[0, 1]:.4f}, sizes {abs(said).mean():.4f} {abs(real).mean():.4f}')
    assert np.corrcoef(real, said)[0, 1] > .95
    # nothing is left changed by judging, and a cut that separates nothing saves nothing
    state = m.state()
    _, saved = apart(m, known, new, scale, rng, [(12, 23), (0, 1)], 32)
    assert all((a == b).all() for a, b in zip(state[0], m.Z)) and (state[1] == m.zone).all()
    print('z of the true run and of position 0:', [round(float(z_of(sure(s))), 1) for s in saved])
    a = argparse.Namespace(pick=8, each=40, runs=4, gates_asked=32, sure=3., steps=10)
    out = []
    for labels in (y, None):
        rng = np.random.default_rng(1)
        m = Free(len(W), 10, 40, 4, rng, 6)
        if labels is None:
            keep = np.random.default_rng(1)
            Free(len(W), 10, 40, 4, keep, 6)
            last, labels = keep.permutation(500)[ends(500)[-2]:], y.copy()
            labels[last] = (labels[last] + 1) % 10
        out.append(learn(m, W, labels, rng, a)[1])
    print('\n'.join(out[0]))
    assert out[0][:-1] == out[1][:-1] and out[0][-1] != out[1][-1]
    print('changed labels of the last block change nothing before it')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--task', default='border', choices=['one', 'border', 'three', 'aba', 'detail'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--examples', type=int, default=2000)
    p.add_argument('--gates', type=int, default=1024)
    p.add_argument('--each', type=int, default=160, help='steps in every block')
    p.add_argument('--runs', type=int, default=4, help='runs proposed in every block')
    p.add_argument('--gates-asked', type=int, default=64)
    p.add_argument('--sure', type=float, default=3.)
    p.add_argument('--steps', type=int, default=2000, help='steps when all curves are known')
    p.add_argument('--pick', type=int, default=8)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    check() if a.mode == 'check' else run(a)
