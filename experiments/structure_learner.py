"""
One learner for every kind of structure. It owns the curves, the random draws, the trials and the decision, and knows nothing about
what a change of structure is. That is known by the circuit, which offers

  run(X)        counts (classes, curves), in the unit of the calibration
  know(X, y)    these are the known curves from now on
  learn(n)      n steps on them, structure as it is (small changes of it that are part of learning included)
  copy(rng)     another circuit that computes the same and knows the same curves
  changes(n)    up to n proposals (key, content), from the known curves only. Equal keys: the same proposal
  apply(what)   the circuit after the change; it learns from there
  code()        nats that name the structure, all of it
  neighbours()  small changes [content] that need no learning, or []
  same(other)   is the structure the same as that of the other

THE CURVES ARRIVE IN BLOCKS (125 known, then 1.41 times as many ...). The circuit learns, proposes changes, and copies with the changes and
unchanged ones learn beside it. All predict the new curves, whose labels nobody has used.
  worth = nats saved on the new curves - growth of code()
A changed copy is accepted if its worth is more than ln(number of different changes tried so far) and more than that of the unchanged copies.
If an unchanged copy is best it is taken, which changes no structure. Then the circuit at hand is compared, on the same curves, with its
neighbours: the best of n is taken if its worth is more than ln n. When all curves are known, the structure stays and the circuit learns.
--last S: in the last block a change that makes the code longer must be worth more than S standard errors over the curves as well. Later
blocks repair what an earlier one accepted by luck, but nothing repairs the last one.

Kinds of circuits: ZonedCircuit (zones with settings, all of it from one_rule.py and predict_rule.py), MapCircuit (not yet).
--plain leaves out ln(tried) and the neighbours. It is then predict_rule.py, change for change (see check).

  python structure_learner.py check
  python structure_learner.py learn --task aba --seed 1        tasks: those of strange.py
"""
import argparse
import time

import numpy as np

import strange  # first: its tasks take the place of those of known_structure.py
import known_structure as ks
import one_rule as o
from predict_rule import All, Free, best_setting, changed, ends
from prequential import Mixture

P = o.P


class ZonedCircuit:
    """Runs of positions form zones; a zone has its versions of the gates and reads the inputs through settings"""

    def __init__(self, m, rng, pick=8, learner=None):
        self.m, self.rng, self.pick, self.learner = m, rng, pick, learner

    @staticmethod
    def new(d, classes, gates, rng, pick):
        return ZonedCircuit(Free(d, classes, gates // 4, 4, rng, 6), rng, pick)

    def run(self, X):
        return self.m.run(X) / (self.m.c.votes * P) ** .5

    def know(self, X, y):
        self.m.run(X)
        self.learner = All(self.m, y, self.rng, np.zeros(len(y), int), np.float32(1.4 / (self.m.c.votes * P) ** .5), self.pick)
        self.evidence = o.Evidence(self.m.X)

    def learn(self, steps, look=False):
        """look: collect what `changes` needs"""
        self.learner.evidence = self.evidence if look else None
        for _ in range(steps):
            self.learner.step()

    def copy(self, rng):
        t, main = self.m.twin(rng), self.learner
        return ZonedCircuit(t, rng, self.pick, All(t, main.y, rng, main.block, main.scale, self.pick))

    def changes(self, most):
        m, main, zones, ways = self.m, self.learner, np.unique(self.m.zone), []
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
        while len(ways) < most:
            _, way = self.evidence.birth(m, seen)
            if way is None:
                break
            both = [way] if way[1] is None or way[2] >= 8 else [way[:2] + (-1,), way[:2] + (best_setting(self.evidence, m, *way[:2]),)]
            seen += [way] if len(both) == 1 else [way[:2] + (k,) for k in range(-1, 8)]  # next time another run
            ways += both[:most - len(ways)]
        return [(w, w) for w in ways]

    def apply(self, what):
        if what[0] == 'shift':
            self.m.zone[list(what[1])] = what[2]
            self.m.sync()
        else:
            changed(self.m, what, np.unique(self.m.zone))

    def code(self):
        live = np.zeros_like(self.learner.live)
        self.m.look(live)
        return sum(self.m.nats(live))

    def neighbours(self):
        """Every border one or two positions to the left or right, if it does not cross another one"""
        z, out = self.m.zone, []
        for b in np.flatnonzero(np.diff(z)):
            for n in (1, 2):
                for at, to in ((range(b - n + 1, b + 1), z[b + 1]), (range(b + 1, b + n + 1), z[b])):
                    if at[0] >= 0 and at[-1] < P and len({z[p] for p in at}) == 1:
                        out.append(('shift', tuple(int(p) for p in at), int(to)))
        return out

    def same(self, other):
        a, b = self.m, other.m
        return bool(((a.zone[:, None] == a.zone) == (b.zone[:, None] == b.zone)).all() and (a.unit[a.zone] == b.unit[b.zone]).all())

    def name(self, what):
        i, j, k = what
        if i == 'shift':
            return f'{j[0]}-{j[-1]} over the border to zone {k}'
        return f'zone {j} into {k}' if i == 'death' else f'zone {i} setting {k}' if j is None else f'{i}-{j - 1} ' + (f'to zone {k - 8}' if k >= 8 else 'copy' if k < 0 else f'setting {k}')

    def shape(self):
        return ks.by_first(self.m.zone)


class MapCircuit:
    """
    NOT YET: places share their gates along a given map and depart from it (free_by_trial.py, whose author described the following).
      changes(n)    one departure = one gate gets a new wire and table at a SET of places, found by the gradients: the places that gain.
                    key = (gate, side, channel, distance, table), relative to the place and without the set. To return is the same kind
                    of change: a place takes over the gate that others have.
      apply(what)   the set gets its own gate. The circuit computes something new at once, unlike a new zone
      code()        which places have left at which gate, and the gate that they have
      rivals        the same new gate at ALL places: is it these places that differ, or was the common gate not good yet?
      neighbours()  the set with one place more or fewer, the wire at distance +-1
    """

    def __init__(self, m, partner, rng):
        raise NotImplementedError

    def run(self, X): ...
    def know(self, X, y): ...
    def learn(self, steps, look=False): ...
    def copy(self, rng): ...
    def changes(self, most): ...
    def apply(self, what): ...
    def code(self): ...
    def neighbours(self): ...
    def same(self, other): ...
    def name(self, what): ...
    def shape(self): ...


class StructureLearner:
    def __init__(self, circuit, X, y, rng, each=40, rivals=4, unchanged=1, steps=2330, plain=False, last=0., watch=None):
        self.last = last
        self.circuit, self.rng, self.each, self.rivals, self.unchanged, self.steps, self.plain, self.watch = circuit, rng, each, rivals, unchanged, steps, plain, watch
        order = rng.permutation(len(y))
        self.X, self.y = np.ascontiguousarray(X[:, order]), y[order]
        self.mixture, self.tried, self.history, self.accepted, self.paid, self.trials = Mixture(), set(), [], [], 0., 0.

    def predict(self, circuit, block, weights):
        """(nats of every new label, the mixture afterwards)"""
        own = Mixture()
        own.w = weights.copy()
        return own.pay(circuit.run(np.ascontiguousarray(self.X[:, block])), self.y[block]), own

    def learn(self):
        stops = ends(len(self.y))
        for n, new in zip(stops, stops[1:]):
            self.block(n, new)
        self.circuit.know(self.X, self.y)
        self.circuit.learn(self.steps)
        return self

    def block(self, n, new):
        main, block = self.circuit, slice(n, new)
        main.know(np.ascontiguousarray(self.X[:, :n]), self.y[:n])
        main.learn(self.each, look=True)
        start = time.perf_counter()
        trials = []
        for key, what in main.changes(self.rivals) + [(None, None)] * self.unchanged:
            t = main.copy(self.rng)
            if what is not None:
                t.apply(what)
                self.tried.add(key)
            t.learn(self.each)
            trials.append((what, t))
        self.trials += time.perf_counter() - start
        main.learn(self.each)
        base, weights = main.code(), self.mixture.w.copy()
        lengths = [t.code() for _, t in trials]
        nats, self.mixture = self.predict(main, block, weights)
        self.paid += nats.sum()
        need, best, words = 0. if self.plain else np.log(max(1, len(self.tried))), (0., None), []
        for (what, t), length in zip(trials, lengths):
            other, own = self.predict(t, block, weights)
            save = nats - other
            worth, gone = save.sum() - (length - base), what is not None and t.same(main)  # gone: undone while it learned, nothing to accept
            name = 'unchanged' if what is None else main.name(what) + ' (gone)' * gone
            words.append(f'{name} saves {save.sum():.0f}+-{save.std() * len(save) ** .5:.0f} code {length - base:+.0f}')
            final = self.last * save.std() * len(save) ** .5 if new == len(self.y) and what is not None and length > base + 1e-9 else 0.
            if worth > best[0] and not gone and (what is None or worth > max(need, final)):
                best = worth, (t, own, other, length, name, what)
        before, taken = main.shape(), 'none'
        if best[1]:
            self.circuit, self.mixture, nats, base, taken, what = best[1]
            if what is not None:
                self.accepted.append(('trial', n, taken, before, self.circuit.shape()))
        if not self.plain:
            taken += self.shift(block, weights, nats, base, n)
        self.history.append(f'{n} known, {new - n} new: ' + '; '.join(words) + f' | need {need:.1f} -> {taken} | {self.circuit.shape()}')
        if self.watch:
            self.watch(self.history[-1])

    def shift(self, block, weights, nats, length, n):
        """The circuit at hand against its neighbours, all without learning"""
        some, best = self.circuit.neighbours(), (0., None)
        for what in some:
            t = self.circuit.copy(self.rng)
            t.apply(what)
            other, own = self.predict(t, block, weights)
            worth = (nats - other).sum() - (t.code() - length)
            if worth > max(best[0], np.log(len(some))):
                best = worth, (t, own, what)
        if not best[1]:
            return ''
        before = self.circuit.shape()
        self.circuit, self.mixture, what = best[1]
        self.accepted.append(('neighbour', n, self.circuit.name(what), before, self.circuit.shape()))
        return f' and {self.circuit.name(what)} ({best[0]:.1f} of {len(some)})'


def sound(region, before, after):
    """(no true region is spread over two zones, the agreement with the true regions rose)"""
    code = lambda s: np.array([ord(x) for x in s])
    whole = all(len(set(code(after)[region == r])) == 1 for r in np.unique(region))
    return whole, ks.rand_index(code(after), region) > ks.rand_index(code(before), region) + 1e-9


def run(a):
    W, y, Wt, yt = ks.bits(a.examples, a.data)
    region, rules = ks.regions(a.task, a.seed)
    W, Wt = np.ascontiguousarray(ks.apply(W, region, rules)), np.ascontiguousarray(ks.apply(Wt, region, rules))
    rng, start, cpu = np.random.default_rng(a.seed), time.perf_counter(), time.process_time()
    s = StructureLearner(ZonedCircuit.new(len(W), 10, a.gates, rng, a.pick), W, y, rng, a.each, a.rivals, a.same, a.steps, a.plain, a.last).learn()
    seconds, cpu = time.perf_counter() - start, time.process_time() - cpu
    c = s.circuit
    train, test = (100 * float((c.run(x).argmax(0) != z).mean()) for x, z in ((W, y), (Wt, yt)))
    verdict = [(*x, *sound(region, *x[3:])) for x in s.accepted]
    print(f'{a.task} structure_learner{" plain" * a.plain}{f" last {a.last:g}" * (a.last > 0)} data {a.data} seed {a.seed} | wrong: train {train:.1f}% test {test:.2f}% | paid {s.paid:.0f} | agree {ks.rand_index(c.m.zone, region):.2f} zones {len(np.unique(c.m.zone))}'
          f' | accepted {len(verdict)} whole {sum(v[5] for v in verdict)} better {sum(v[6] for v in verdict)} | trials {s.trials:.0f} s processor {cpu:.0f} s | {seconds:.0f} s')
    print('true  ' + ks.by_first(region) + ' ' + ' '.join(rules))
    print('zones ' + c.shape())
    for kind, n, name, before, after, whole, better in verdict:
        print(f'accepted {kind} at {n}: {name}, {before} to {after} whole {int(whole)} better {int(better)}')
    for h in s.history:
        print('block ' + h)


def check():
    """--plain is predict_rule.py, the interface hides no label, neighbours compute what they claim"""
    import predict_rule
    W, y, _, _ = ks.bits(700, 7)
    for task in ('aba', 'strange'):
        region, rules = ks.regions(task, 1)
        X = np.ascontiguousarray(ks.apply(W, region, rules))
        a = argparse.Namespace(pick=4, each=12, rivals=4, same=1, steps=10)
        rng = np.random.default_rng(1)
        m = Free(len(X), 10, 40, 4, rng, 6)
        _, old, paid, _, _ = predict_rule.learn(m, X, y, rng, a)
        after = rng.integers(1 << 40)
        rng = np.random.default_rng(1)
        s = StructureLearner(ZonedCircuit.new(len(X), 10, 160, rng, 4), X, y, rng, 12, 4, 1, 10, True).learn()
        words = lambda h, i, j: h.split(i)[1].split(j)[0]
        assert [words(h, ' nats each: ', ' ->') for h in old] == [words(h, ' new: ', ' | need') for h in s.history]
        assert [words(h + ' instead', '-> ', ' instead') for h in old] == [words(h, '-> ', ' | ') for h in s.history]
        assert paid == s.paid and rng.integers(1 << 40) == after
        for u, v in zip((*m.Z, m.zone, m.unit), (*s.circuit.m.Z, s.circuit.m.zone, s.circuit.m.unit)):
            assert (u == v).all()
    print('without its additions it is predict_rule.py: every trial, every decision, the circuit at the end and the next random number')
    strict = []
    for last in (0., 1e9):  # changes nothing before the last block, and there it lets no longer code pass
        rng = np.random.default_rng(1)
        strict.append(StructureLearner(ZonedCircuit.new(len(X), 10, 160, rng, 4), X, y, rng, 12, 4, 1, 2, last=last))
        strict[-1].learn()
    assert strict[0].history[:-1] == strict[1].history[:-1]
    assert all(c[1] != ends(700)[-2] or c[0] == 'neighbour' or len(set(c[4])) <= len(set(c[3])) for c in strict[1].accepted)
    c = s.circuit
    c.m.zone[:] = np.repeat([0, 1, 0], [10, 12, 11])
    c.m.sync()
    c.learner.evaluate()
    assert abs(c.code() - c.learner.length) < 1e-9
    shifts = c.neighbours()
    assert len(shifts) == 8 and ('shift', (8, 9), 1) in shifts and ('shift', (22,), 1) in shifts
    for what in shifts:
        t = c.copy(np.random.default_rng(2))
        assert t.same(c) and (t.run(X) == c.run(X)).all()
        t.apply(what)
        assert not t.same(c) and (np.flatnonzero(t.m.zone != c.m.zone) == what[1]).all()
    out = []
    for z in (y, None):  # labels of the last block must not matter before it
        if z is None:
            rng = np.random.default_rng(1)
            Free(len(X), 10, 40, 4, rng, 6)
            last, z = rng.permutation(700)[ends(700)[-2]:], y.copy()
            z[last] = (z[last] + 1) % 10
        rng = np.random.default_rng(1)
        out.append(StructureLearner(ZonedCircuit.new(len(X), 10, 160, rng, 4), X, z, rng, 12, 4, 1, 2).learn().history)
    assert out[0][:-1] == out[1][:-1] and out[0][-1] != out[1][-1]
    r = np.repeat([0, 1, 0], [10, 12, 11])
    s = lambda *n: ''.join(x * k for x, k in zip('ABAC', n))
    assert sound(r, 'A' * 33, s(10, 12, 11)) == (True, True) and sound(r, 'A' * 33, s(9, 13, 11)) == (False, True) and sound(r * 0, 'A' * 33, s(9, 24)) == (False, False)
    print('neighbours move what they say, codes agree, labels of the last block change nothing before it')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--task', default='border', choices=['one', 'border', 'three', 'aba', 'detail', 'strange', 'random'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--examples', type=int, default=2000)
    p.add_argument('--gates', type=int, default=1024)
    p.add_argument('--each', type=int, default=40, help='steps before changes are proposed, and again beside the trials, for every block')
    p.add_argument('--rivals', type=int, default=4)
    p.add_argument('--same', type=int, default=1, help='unchanged copies in every trial')
    p.add_argument('--steps', type=int, default=2330, help='steps when all curves are known')
    p.add_argument('--pick', type=int, default=8)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--plain', action='store_true', help='without ln(tried) and neighbours: predict_rule.py')
    p.add_argument('--last', type=float, default=0., help='standard errors that added structure needs in the last block')
    a = p.parse_args()
    check() if a.mode == 'check' else run(a)
