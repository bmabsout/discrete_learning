"""
The second criterion for one_rule.py: structure is accepted if it predicts coming curves better.

The curves arrive in blocks: 125 are known at first, then 1.41 times as many, and so on. Before a block is learned from, the
circuit as it is and up to --rivals circuits with a change of structure, which have learned equally long from the same known
curves, predict its labels. The nats that a change saves on the block, minus what it adds to the code of the structure
(borders, zones, settings, see one_rule.py), decide: the best one is taken if that is positive. Gates and versions have no price.
This is one rule for changes of STRUCTURE that come as proposals, not for every change. Gates, single positions at a border and
settings of single units change on the known curves, if loss + code of the structure goes down, as in the other methods: this is
learning, and no unseen curve is spent on it. When all curves are known, no more structure is proposed.

A changed copy can win by the luck of its own learning. So one unchanged copy (--same) starts at the same moment, learns equally
long and competes under the same rule. If it wins, it is taken and the structure stays.

The changes: a run becomes a new zone (a copy or one of 8 translations), or joins another zone, a zone gets another setting,
a zone vanishes. They are proposed as in one_rule.py, by the gradients. The gradients find the place of a new zone well, but not
whether a setting fits it, so every run that is proposed as a new zone enters twice: as a plain copy and with its best setting.

  python predict_rule.py check
  python predict_rule.py learn --task aba --seed 1
"""
import argparse
import time

import numpy as np

import known_structure as ks
import one_rule as o
from prequential import Mixture

P, SAME = o.P, ('same', 0, 0)


class Free(o.Zoned):
    """Gates and versions cost nothing"""

    def nats(self, live):
        zones, settings, _ = super().nats(live)
        return zones, settings, 0.

    def price(self, g, t):
        return 1e-3 * super().price(g, t)  # among equals the common version, and fewer wires

    def twin(self, rng):
        m = Free(self.d, self.J, self.c.at[-2] - self.c.at[-3], len(self.c.at) - 2, rng, self.most)
        m.back(self.state())
        m.X, m.V, m.S, m.was, m.set = self.X, self.V.copy(), self.S.copy(), self.was.copy(), self.set.copy()
        return m


class All(o.Learner):
    """All known curves choose and judge"""

    def step(self, held=None):
        self.block = np.full(len(self.y), -9)  # in none of the blocks that take turns as judges, so all choose
        return super().step()

    def attempt(self, kind, change, judge):
        return super().attempt(kind, change, np.arange(len(self.y)))


def ends(examples, first=125, factor=2 ** .5):
    out, n = [], float(first)
    while n < examples / 1.2:
        out.append(int(round(n)))
        n *= factor
    return out + [examples]


def changed(m, way, zones):
    """What a proposal does to the twin m. way: (first, end, settings) as from Evidence.birth, or ('death', a, b)"""
    i, j, k = way
    if i == 'death':
        m.zone[m.zone == j] = k
    elif j is None:
        m.set_units(i, np.arange(o.UNITS), k)
    elif k >= 8:
        m.zone[i:j] = k - 8
    else:
        z, old = next(z for z in range(m.most) if z not in zones), m.zone[i]
        for w in m.Z:
            w[z] = w[old]
        m.unit[z] = m.unit[old]
        if k >= 0:
            m.set_units(z, np.arange(o.UNITS), k)
        m.zone[i:j] = z
    m.sync()


def best_setting(evidence, m, i, j):
    """Read through which of the 8 settings does the run i:j go best with the rest of its zone"""
    rest = m.zone == m.zone[i]
    rest[i:j] = False
    return int(np.argmax([evidence.S[k][i:j][:, rest].sum() for k in range(8)]))


def predict(m, X, y, mixture):
    """Nats for the labels of new curves. The signals of m are lost"""
    return mixture.pay(m.run(X) / (m.c.votes * P) ** .5, y)


def learn(m, X, y, rng, a, watch=None):
    order = rng.permutation(len(y))
    X, y = np.ascontiguousarray(X[:, order]), y[order]
    scale, mixture = np.float32(1.4 / (m.c.votes * P) ** .5), Mixture()
    stops, history, spent, spent_on_rivals, paid = ends(len(y)), [], 0, 0., 0.
    unit = lambda some: predict(m, X[:, some], y[some], mixture).sum()
    for n, new in zip(stops, stops[1:]):
        m.run(np.ascontiguousarray(X[:, :n]))
        main = All(m, y[:n], rng, np.zeros(n, int), scale, a.pick)
        main.evidence = o.Evidence(m.X)
        for _ in range(a.each):
            main.step()
        main.evidence, evidence = None, main.evidence
        zones, ways, start = np.unique(m.zone), [], time.perf_counter()
        if len(zones) > 1:  # the zone that can vanish at the lowest loss now
            main.evaluate()
            old, found = m.state(), []
            for b in zones:
                for c in zones:
                    if b != c:
                        m.zone[m.zone == b] = c
                        m.sync()
                        main.evaluate()
                        found.append((main.loss.sum() + main.length, int(b), int(c)))
                        m.back(old)
            ways.append(('death', *min(found)[1:]))
            main.evaluate()
        seen = []
        while len(ways) < a.rivals:
            _, way = evidence.birth(m, seen)
            if way is None:
                break
            both = [way] if way[1] is None or way[2] >= 8 else [way[:2] + (-1,), way[:2] + (best_setting(evidence, m, *way[:2]),)]
            seen += [way] if len(both) == 1 else [way[:2] + (k,) for k in range(-1, 8)]  # next time another run
            ways += both[:a.rivals - len(ways)]
        ways += [SAME] * a.same
        rivals = []
        for way in ways:
            t = m.twin(rng)
            if way != SAME:
                changed(t, way, zones)
            t = All(t, y[:n], rng, main.block, scale, a.pick)
            for _ in range(a.each):
                t.step()
            t.evaluate()
            rivals.append(t)
        spent_on_rivals += time.perf_counter() - start
        for _ in range(a.each):
            main.step()
        main.evaluate()
        spent += a.each * (2 + len(rivals))
        weights = mixture.w.copy()
        block, base = slice(n, new), main.length
        nats = predict(m, np.ascontiguousarray(X[:, block]), y[block], mixture)
        paid += nats.sum()
        best, words, without = (0., None), [], (0., 'none')
        for way, t in zip(ways, rivals):
            other = Mixture()
            other.w = weights.copy()
            save = nats - predict(t.m, np.ascontiguousarray(X[:, block]), y[block], other)
            worth = save.sum() - (t.length - base)
            name = 'unchanged' if way == SAME else f'zone {way[1]} into {way[2]}' if way[0] == 'death' else f'zone {way[0]} setting {way[2]}' if way[1] is None else f'{way[0]}-{way[1] - 1} ' + (f'to zone {way[2] - 8}' if way[2] >= 8 else 'copy' if way[2] < 0 else f'setting {way[2]}')
            same = ((t.m.zone[:, None] == t.m.zone) == (m.zone[:, None] == m.zone)).all() and (t.m.unit[t.m.zone] == m.unit[m.zone]).all()
            name += ' (gone)' * bool(same and way != SAME)  # the change did not last while it learned: nothing to accept
            words.append(f'{name} saves {save.sum():.0f}+-{save.std() * len(save) ** .5:.0f} code {t.length - base:+.0f}')
            if way != SAME and not same and worth > without[0]:
                without = worth, name
            if worth > best[0] and (way == SAME or not same):
                best = worth, (t.m, other, name)
        if best[1]:
            m.back(best[1][0].state())
            mixture = best[1][1]
        history.append(f'{n} known, {new - n} new, {nats.sum() / len(nats):.3f} nats each: ' + '; '.join(words) + f' -> {best[1][2] if best[1] else "none"}' + f' instead of {without[1]}' * bool(best[1] and best[1][2] == 'unchanged'))
        if watch:
            watch(history[-1], m)
    m.run(X)
    main = All(m, y, rng, np.zeros(len(y), int), scale, a.pick)
    for _ in range(a.steps):
        main.step()
    main.evaluate()
    return main, history, paid, spent, spent_on_rivals


def run(a):
    W, y, Wt, yt = ks.bits(a.examples, a.data)
    region, rules = ks.regions(a.task, a.seed)
    W, Wt = np.ascontiguousarray(ks.apply(W, region, rules)), np.ascontiguousarray(ks.apply(Wt, region, rules))
    rng, start, cpu = np.random.default_rng(a.seed), time.perf_counter(), time.process_time()
    m = Free(len(W), 10, a.gates // 4, 4, rng, 6)
    t, history, paid, spent, rivals = learn(m, W, y, rng, a)
    seconds, cpu = time.perf_counter() - start, time.process_time() - cpu
    v = ks.versions(m, t.live)
    count = np.array([len(np.unique(x[x >= 0])) for x in v.T])
    names, loss, length = ks.by_first(m.zone), t.loss.sum(), t.length
    used = {names[p]: np.bincount(m.unit[m.zone[p]], minlength=8).tolist() for p in range(P)}
    train, test = (100 * float((m.run(x).argmax(0) != z).mean()) for x, z in ((W, y), (Wt, yt)))
    print(f'{a.task} predict_rule data {a.data} seed {a.seed} | wrong: train {train:.1f}% test {test:.1f}% | loss {loss:.0f} | code of the structure {length:.0f} | labels paid while learning {paid:.0f}'
          f' | gates {(count > 0).sum()}, split {(count > 1).sum()} | zones {len(used)} agree {ks.rand_index(m.zone, region):.2f} | steps {spent}+{a.steps}, rivals took {rivals:.0f} s | processor {cpu:.0f} s | {seconds:.0f} s')
    print('true  ' + ks.by_first(region) + ' ' + ' '.join(rules))
    print('zones ' + names)
    for k, x in used.items():
        print(f'settings {k}: units with setting 0-7: {x}')
    for h in history:
        print('block ' + h)


def check():
    """The rivals start as the circuit is, unseen curves are never learned from, and losses and codes equal a plain evaluation"""
    W, y, _, _ = ks.bits(500, 7)
    region, rules = ks.regions('aba', 1)
    W = np.ascontiguousarray(ks.apply(W, region, rules))
    exact = o.comb
    o.comb = lambda n, k: float(exact(n, k))  # np.log in o.plain cannot take very long integers
    evaluate, count, rng = o.Learner.evaluate, [0], np.random.default_rng(1)
    m = Free(len(W), 10, 40, 4, rng, 6)
    a = argparse.Namespace(pick=4, each=12, rivals=4, same=1, steps=10)

    def compare(self):
        evaluate(self)
        loss, _ = o.plain(self.m, self.y, self.scale)
        assert abs(loss - self.loss).max() < 1e-4
        zones, settings, _ = o.Zoned.nats(self.m, self.live)
        assert abs(self.length - zones - settings) < 1e-9
        count[0] += 1
    o.Learner.evaluate = compare
    try:
        _, history, paid, _, _ = learn(m, W, y, rng, a)
    finally:
        o.Learner.evaluate = evaluate
    print(count[0], 'evaluations equal a plain one;', len(history), 'blocks,', round(paid), 'nats paid')
    print('\n'.join(history))
    # labels of a block must not matter for anything before it is known: change the last block's labels, all earlier entries stay
    out = []
    for z in (y, None):
        rng = np.random.default_rng(1)
        m = Free(len(W), 10, 40, 4, rng, 6)
        if z is None:
            keep = np.random.default_rng(1)
            Free(len(W), 10, 40, 4, keep, 6)
            last, z = keep.permutation(500)[ends(500)[-2]:], y.copy()
            z[last] = (z[last] + 1) % 10
        out.append(learn(m, W, z, rng, a)[1])
    assert out[0][:-1] == out[1][:-1] and out[0][-1] != out[1][-1]
    print('changed labels of the last block change nothing before it')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--task', default='border', choices=['one', 'border', 'three', 'aba', 'detail'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--examples', type=int, default=2000)
    p.add_argument('--gates', type=int, default=1024)
    p.add_argument('--each', type=int, default=40, help='steps before rivals are made, and again beside them, for every block')
    p.add_argument('--rivals', type=int, default=4)
    p.add_argument('--same', type=int, default=1, help='unchanged copies among the rivals')
    p.add_argument('--steps', type=int, default=1500, help='steps when all curves are known')
    p.add_argument('--pick', type=int, default=8)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    check() if a.mode == 'check' else run(a)
