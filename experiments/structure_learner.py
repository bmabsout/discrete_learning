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
  adds(other)   does this circuit have more structure than the other: see --last

THE CURVES ARRIVE IN BLOCKS (125 known, then 1.41 times as many ...). The circuit learns, proposes changes, and copies with the changes and
unchanged ones learn beside it. All predict the new curves, whose labels nobody has used.
  worth = nats saved on the new curves - growth of code()
A changed copy is accepted if its worth is more than ln(number of different changes tried so far) and more than that of the unchanged copies.
If an unchanged copy is best it is taken, which changes no structure. Then the circuit at hand is compared, on the same curves, with its
neighbours: the best of n is taken if its worth is more than ln n. When all curves are known, the structure stays and the circuit learns.
--last S: in the last block a change that adds structure must be worth more than S standard errors over the curves as well. Later
blocks repair what an earlier one accepted by luck, but nothing repairs the last one.
--margin S: in every block a change must be worth more than ln(1 + tried) + S standard errors.
--rest: a change that predicts worse by more than 3 standard errors is not tried in the next block, after its second such loss in the next
two, then four, until the structure changes. Another proposal takes its place, or else the circuit learns in the time of the trials.

Kinds of circuits: ZonedCircuit (zones with settings, all of it from one_rule.py and predict_rule.py), MapCircuit (gates shared along a
map, or a map forgotten).
--plain leaves out ln(tried) and the neighbours. It is then predict_rule.py, change for change (see check).

  python structure_learner.py check
  python structure_learner.py check_map
  python structure_learner.py learn --task wrong --examples 8000 --each 15 --steps 60 [--hold kept|none]   gates at places, with a map
  python structure_learner.py learn --task aba --seed 1        tasks: those of strange.py
"""
import argparse
import time

import numpy as np

import strange  # first: its tasks take the place of those of known_structure.py
import known_structure as ks
import one_rule as o
import from_scratch as FS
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

    def adds(self, other):
        return self.code() > other.code() + 1e-9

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
    40 places with gates of their own, or all with the same gates along a map (the circuits of from_scratch.py: given, mirror, free).
    Two changes, each of the whole circuit:
      forget   every place keeps the shared gates as they are now, and from then on changes them alone
      return   the shared circuit takes over again as it was when the map was forgotten. It has waited on a shelf, and learns there only
               in trials. After a while without the map a slot means something else at every place, so there is no way back by copying gates
    One unit of learning is `steps(way, curves)` steps, about a second of processor time for every 1000 curves.
    """
    BITS, LAYERS, VOTES = 8, [128, 128], 12

    def __init__(self, m, shelf=None, fresh=False):
        self.m, self.shelf, self.fresh = m, shelf, fresh  # shelf: the shared circuit, if the map is forgotten

    @staticmethod
    def new(way, rng):
        return MapCircuit(MapCircuit.empty(way, rng), None, True)

    @staticmethod
    def empty(way, rng):
        return FS.Circuit(MapCircuit.BITS, MapCircuit.LAYERS, MapCircuit.VOTES, 10, rng, way, 0., FS.P - 1)

    @staticmethod
    def twin(m, way, rng):
        t = MapCircuit.empty(way, rng)
        t.C[:], t.O[:], t.T[:], t.s = m.C, m.O, m.T, m.s
        return t

    def run(self, X):
        return self.m.run(X)[1] / (self.m.votes * FS.P) ** .5

    def know(self, X, y):
        self.X, self.y = X, y

    def learn(self, units, look=False):
        if units:
            FS.learn(self.m, self.X, self.y, steps=max(1, round(units * steps('forgotten' if self.shelf else self.m.way, len(self.y)))), sharp=1., awake=self.fresh)
            self.fresh = False

    def copy(self, rng):
        t = MapCircuit(self.twin(self.m, self.m.way, rng), self.shelf)
        t.know(self.X, self.y)
        return t

    def changes(self, most):
        way = 'forget' if self.m.way != 'free' else 'return' if self.shelf is not None else None
        return [(way, way)][:most] if way else []

    def apply(self, what):
        if what == 'forget':
            self.shelf, self.m = self.m, self.twin(self.m, 'free', self.m.rng)
        else:
            self.m, self.shelf = self.shelf, None  # the circuit itself, not a copy: what it learns in the trial stays on the shelf

    def adds(self, other):
        """Whether this circuit has more of its own than the other"""
        return self.m.way == 'free' != other.m.way

    def code(self):
        return np.log(2.)  # the map or none

    def neighbours(self):
        return []

    def same(self, other):
        return self.m.way == other.m.way

    def name(self, what):
        return what

    def shape(self):
        return self.m.way


SPEED = {  # steps in one second of processor time, one thread, four programs side by side
    'curves': (500, 707, 1000, 1414, 2000, 2828, 4000, 5657, 8000), 'given': (726, 650, 619, 469, 365, 261, 177, 138, 102),
    'mirror': (556, 538, 526, 503, 500, 467, 448, 429, 383), 'free': (401, 390, 383, 371, 369, 372, 363, 337, 319), 'forgotten': (314, 303, 328, 296, 295, 278, 276, 240, 237)}


def steps(way, curves):
    """One unit in steps. Measured once and then fixed, so that a run repeats exactly"""
    return curves / 1000 * np.interp(np.log(curves), np.log(SPEED['curves']), SPEED[way])


class StructureLearner:
    always = False  # True: `last` holds in every block and for every change

    def __init__(self, circuit, X, y, rng, each=40, rivals=4, unchanged=1, steps=2330, plain=False, last=0., watch=None, first=125, margin=0., rest=False):
        self.last, self.first, self.margin, self.rest, self.asleep, self.blocks = last, first, margin, rest, {}, 0
        self.circuit, self.rng, self.each, self.rivals, self.unchanged, self.steps, self.plain, self.watch = circuit, rng, each, rivals, unchanged, steps, plain, watch
        order = rng.permutation(len(y))
        self.X, self.y = np.ascontiguousarray(X[:, order]), y[order]
        self.mixture, self.tried, self.history, self.accepted, self.paid, self.trials, self.bill = Mixture(), set(), [], [], 0., 0., []

    def predict(self, circuit, block, weights):
        """(nats of every new label, the mixture afterwards)"""
        own = Mixture()
        own.w = weights.copy()
        return own.pay(circuit.run(np.ascontiguousarray(self.X[:, block])), self.y[block]), own

    def learn(self):
        stops = ends(len(self.y), self.first)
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
        trials, resting = [], {k for k, (_, wake) in self.asleep.items() if wake > self.blocks}
        wanted = main.changes(self.rivals + len(resting))
        ready = [c for c in wanted if c[0] not in resting][:self.rivals]
        planned = ready + [(None, None)] * (self.unchanged if ready or not wanted else 0)  # unchanged copies only beside changed ones
        main.learn(self.each * (min(self.rivals, len(wanted)) + self.unchanged - len(planned)))  # the time of the trials that rest
        for key, what in planned:
            t = main.copy(self.rng)
            if what is not None:
                t.apply(what)
                self.tried.add(key)
            t.learn(self.each)
            trials.append((key, what, t))
        self.trials += time.perf_counter() - start
        main.learn(self.each)
        base, weights = main.code(), self.mixture.w.copy()
        lengths = [t.code() for *_, t in trials]
        nats, self.mixture = self.predict(main, block, weights)
        self.paid += nats.sum()
        self.bill.append((n, new, float(nats.sum())))
        tried = len(self.tried) + (self.margin > 0)  # with a margin `stay as it is` counts as a choice
        need, best, words = 0. if self.plain else np.log(max(1, tried)), (0., None), []
        for (key, what, t), length in zip(trials, lengths):
            other, own = self.predict(t, block, weights)
            save = nats - other
            worth, gone = save.sum() - (length - base), what is not None and t.same(main)  # gone: undone while it learned, nothing to accept
            error = save.std() * len(save) ** .5
            name = 'unchanged' if what is None else main.name(what) + ' (gone)' * gone
            words.append(f'{name} saves {save.sum():.0f}+-{error:.0f} code {length - base:+.0f}')
            final = self.last * error if what is not None and (self.always or new == len(self.y) and t.adds(main)) else 0.
            if worth > best[0] and not gone and (what is None or worth > max(need + self.margin * error, final)):
                best = worth, (t, own, other, length, name, what)
            if self.rest and what is not None and not gone and save.sum() < -3 * error:
                times = self.asleep.get(key, (0, 0))[0]
                self.asleep[key] = times + 1, self.blocks + 1 + 2 ** times
        before, taken = main.shape(), 'none'
        if best[1]:
            self.circuit, self.mixture, nats, base, taken, what = best[1]
            if what is not None:
                self.accepted.append(('trial', n, taken, before, self.circuit.shape()))
        if not self.plain:
            taken += self.shift(block, weights, nats, base, n)
        self.blocks += 1
        if not self.circuit.same(main):
            self.asleep = {}  # what lost against another structure may win against this one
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
    s = StructureLearner(ZonedCircuit.new(len(W), 10, a.gates, rng, a.pick), W, y, rng, a.each, a.rivals, a.same, a.steps, a.plain, a.last, margin=a.margin, rest=a.rest).learn()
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
    print('bill ' + ' '.join(f'{n}-{new}:{x:.1f}' for n, new, x in s.bill))


def run_map(a):
    """A map that is right, wrong (the places in a fixed random order) or a mirror. --hold kept: no trials, the map stays; none: no map ever"""
    shuffled = a.task == 'wrong'
    X, y, Xt, yt = FS.prepare(a.examples, a.data, MapCircuit.BITS, shuffled)
    rng, start, cpu = np.random.default_rng(a.seed), time.perf_counter(), time.process_time()
    way = 'free' if a.hold == 'none' else 'mirror' if a.task == 'mirror' else 'given'
    trials = (1, 1, 1) if not a.hold else (0, 0, 2)  # without trials the circuit learns twice as long in every block: all have the same time
    s = StructureLearner(MapCircuit.new(way, rng), X, y, rng, a.each * trials[2], trials[0], trials[1], a.steps, last=1., first=500, margin=a.margin, rest=a.rest, watch=lambda h: print('block ' + h, flush=True)).learn()
    seconds, cpu = time.perf_counter() - start, time.process_time() - cpu
    train, test = (100 * float((s.circuit.run(x).argmax(0) != z).mean()) for x, z in ((X, y), (Xt, yt)))
    print(f'{a.task} map {a.hold or "learner"} data {a.data} seed {a.seed} | wrong: train {train:.1f}% test {test:.2f}% | paid {s.paid:.0f} | ends {s.circuit.shape()}'
          f' | accepted {" ".join(f"{x[2]}@{x[1]}" for x in s.accepted) or "nothing"} | trials {s.trials:.0f} s processor {cpu:.0f} s | {seconds:.0f} s')
    print('bill ' + ' '.join(f'{n}-{new}:{x:.1f}' for n, new, x in s.bill))


def check_map():
    """The circuit is not changed by forgetting, the shelf keeps the map, a run repeats, labels of the last block change nothing before it"""
    X, y, _, _ = FS.prepare(1000, 7, MapCircuit.BITS)
    for way in ('given', 'mirror'):
        rng = np.random.default_rng(1)
        c = MapCircuit.new(way, rng)
        c.know(X, y)
        c.learn(1)
        tied = lambda m: (m.T == (m.T[:, :1] if way == 'given' else m.T[:, ::-1])).all()
        t = c.copy(rng)
        before = c.run(X)
        assert t.same(c) and (t.run(X) == before).all() and c.changes(1) == [('forget', 'forget')]
        t.apply('forget')
        assert t.adds(c) and not c.adds(t) and not t.same(c) and (t.run(X) == before).all() and tied(t.m)
        t.learn(1)
        assert not tied(t.m) and tied(t.shelf) and (c.run(X) == before).all()
        u = t.copy(rng)
        assert u.changes(1) == [('return', 'return')]
        own = t.run(X)
        u.apply('return')
        assert (u.run(X) == before).all() and u.same(c) and not u.adds(t)
        u.learn(1)
        assert tied(u.m) and t.shelf is u.m and (t.run(X) == own).all() and (c.run(X) == before).all()
    out = []
    for z, rest in ((y, False), (y, False), (None, False), (y, True), (None, True)):
        rng = np.random.default_rng(1)
        if z is None:
            last, z = np.random.default_rng(1), y.copy()
            MapCircuit.new('given', last)
            i = last.permutation(1000)[707:]
            z[i] = (z[i] + 1) % 10
        s = StructureLearner(MapCircuit.new('given', rng), X, z, rng, 1, 1, 1, 1, last=1., first=350, rest=rest)
        s.asleep = {'forget': (1, 1)} if rest else {}  # rests in the first block
        out.append(s.learn())
    assert out[0].history == out[1].history and out[0].paid == out[1].paid and (out[0].circuit.run(X) == out[1].circuit.run(X)).all()
    assert out[0].history[:-1] == out[2].history[:-1] and out[0].history[-1] != out[2].history[-1]
    words = [h.split('new: ')[1].split(' | ')[0] for h in out[3].history]
    assert out[3].history[:-1] == out[4].history[:-1] and words[0] == '' and words[1].startswith('forget'), words
    print('maps: forgetting changes no vote, the shelf keeps the map, runs repeat, labels of the last block change nothing before it')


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
    p.add_argument('mode', choices=['check', 'check_map', 'learn'])
    p.add_argument('--task', default='border', choices=['one', 'border', 'three', 'aba', 'detail', 'strange', 'random', 'right', 'wrong', 'mirror'])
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
    p.add_argument('--margin', type=float, default=0., help='standard errors that every change needs beyond ln(1 + tried)')
    p.add_argument('--rest', action='store_true', help='clear losers are not tried again at once')
    p.add_argument('--hold', choices=['kept', 'none'], help='maps only: no trials')
    a = p.parse_args()
    check() if a.mode == 'check' else check_map() if a.mode == 'check_map' else run_map(a) if a.task in ('right', 'wrong', 'mirror') else run(a)
