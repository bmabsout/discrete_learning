"""
A zone may read the inputs through other glasses: a learned translation of the inputs per zone.

Between inputs and gates stands one relay per input bit. Relay i passes bit j of the same position, negated or not; at
the start j = i. Gates read only relays. A zone can have its own setting, shared by all gates that read the relay. As
for gates the first setting in use is free and every further one costs its description. An upside down half is then
one circuit plus a translation (rule 'upside' of known_structure.py, right for 99.6% of the bits on the real curves).

LANGUAGES: what one setting can say. A unit is one filter at one place of the window, that is 16 thresholds of one number.
  bits    a relay passes any bit, negated or not                               608 relays, ln 1216 nats each
  units   the relays of a unit pass any unit, in order or turned upside down    38 units, ln 76 nats each
  generic the relays of a unit pass their own unit, the one a place to the left or right, or the one mirrored in the window
          (where a difference changes its sign), each as it is or turned: 8 settings, ln 8 nats each. None is chosen for the task
  turn    the relays of a unit pass their own unit, in order or turned          38 units, ln 2 nats each

LEARNING, at the start of every fifth step of known_structure.learn_zones, which is used as it is: some units (bits: relays) of
one zone. The effect q of really flipping a relay over all its readers, at every position of the zone, gives the gain of
every setting to first order. Best gain minus price; all of them together, then one by one, judged by a real evaluation.
Right after a division all units of the new zone are proposed at once, then the better half, quarter, ... .
The relays draw from a generator of their own: with --language none a run is the same as that of zones_on_curves.py.

  python relays.py check
  python relays.py learn --curves mirrored --language turn --price .1 --seed 1
"""
import argparse
import time

import numpy as np

import known_structure as ks
import zones_on_curves as zc
from shared_scaling import effects, softmax

P, BINS = ks.P, ks.BINS
KIND = np.concatenate([np.full(BINS * (ks.WINDOW - w + 1), i) for i, (_, w) in enumerate(ks.FILTERS)])
UNIT = np.concatenate([100 * i + np.tile(np.arange(ks.WINDOW - w + 1), BINS) for i, (_, w) in enumerate(ks.FILTERS)])
UNIT = np.unique(UNIT, return_inverse=True)[1]
LEVEL = np.concatenate([np.repeat(np.arange(BINS), ks.WINDOW - w + 1) for _, w in ks.FILTERS])
MEMBERS = np.stack([np.flatnonzero(UNIT == u) for u in range(UNIT.max() + 1)])  # (units, thresholds)


def generic():
    """(units, 8 settings, relays): as is, left, right, mirrored in the window, and the same four turned"""
    out = []
    for u, r in enumerate(MEMBERS):
        i = KIND[r[0]]
        first = UNIT[KIND == i].min()
        n, o = UNIT[KIND == i].max() + 1 - first, u - first
        code = lambda place, turn: MEMBERS[first + place][::-1] * 2 + 1 if turn else MEMBERS[first + place] * 2
        there = [(o, 0), (o - 1 if o else o, 0), (o + 1 if o + 1 < n else o, 0), (n - 1 - o, int(ks.FILTERS[i][0] != 'levels'))]  # at the edge a move is none
        out.append([code(p, t ^ turn) for turn in (0, 1) for p, t in there])
    return np.array(out)


class Relays(ks.Zones):
    """Zones whose inputs pass through relays: the last d columns of Z are the source of each, nothing, and whether it is negated"""
    X = teacher = mute = None  # mute: positions that do not vote for now
    inside = False

    def __init__(self, d, J, width, depth, rng, most, language='bits'):
        self.d, self.set = d, None
        super().__init__(d, J, width, depth, rng, most)
        self.Z = [np.concatenate([w, np.tile(x, (most, 1))], 1) for w, x in zip(self.Z, (np.arange(d), np.zeros(d, int), np.zeros(d, int)))]
        # groups of relays that are set together, and the settings each can have: codes 2 j + negated, (groups, settings, relays)
        if language in ('bits', 'none'):
            self.group, self.settings = np.arange(d)[:, None], None
            self.cost = np.log(2 * d)
        else:
            both = np.stack([MEMBERS * 2, MEMBERS[:, ::-1] * 2 + 1], 1)
            self.group = MEMBERS
            self.settings = {'turn': lambda: both, 'generic': generic, 'units': lambda: np.tile(both.reshape(1, -1, BINS), (len(MEMBERS), 1, 1))}[language]()
            self.cost = np.log(self.settings.shape[1])
        self.sync()

    def codes(self):
        return self.Z[0][:, self.c.K:] * 2 + self.Z[2][:, self.c.K:]

    def put(self, z, relays, codes):
        self.Z[0][z, self.c.K + relays], self.Z[2][z, self.c.K + relays] = codes // 2, codes % 2
        self.sync()

    def sync(self):
        K = self.c.K
        for w, z in zip((self.A, self.B, self.T), self.Z):
            w[:P] = z[self.zone, :K]
        if self.Z[0].shape[1] > K:
            self.code = self.codes()[self.zone]

    def run(self, X):
        self.X, self.set = X, self.code.copy()
        return super().run(np.stack([X[k // 2, :, p] ^ (k % 2).astype(np.uint8)[:, None] for p, k in enumerate(self.code)], 2))

    def rerun(self, live):
        new = self.code != self.set
        for p in np.flatnonzero(new.any(1)):
            i, k = np.flatnonzero(new[p]), self.code[p, new[p]]
            self.V[p, i] = self.X[k // 2, :, p] ^ (k % 2).astype(np.uint8)[:, None]
            changed = np.concatenate([new[p], np.zeros(self.c.K, bool)])
            self.was[p][0, changed[self.A[p]] | changed[self.B[p]]] = -1  # refresh computes these gates again
        self.set, self.inside = self.code.copy(), True
        counts = super().rerun(live)
        self.inside = False
        return counts

    def deviations(self, live):
        """How many settings beyond the first are in use, over all groups of relays"""
        used = np.unique(self.zone)
        first = [np.flatnonzero(self.zone == z)[0] for z in used]
        use, code, total = live[first][:, self.group].any(2), self.codes()[used][:, self.group], 0
        for i in range(1, len(used)):
            new = use[i].copy()
            for j in range(i):
                new &= ~(use[j] & (code[i] == code[j]).all(1))
            total += (new & use[:i].any(0)).sum()
        return total

    def description(self, live):
        full = self.Z
        self.Z = [w[:, :self.c.K] for w in full]
        gates, self.Z = super().description(live), full
        n = self.deviations(live)
        return gates + (n * self.cost + (0 if gates else P * np.log(len(np.unique(self.zone)))) if n else 0)

    def count(self, S):
        return super().count(S) if self.mute is None else S[~self.mute].sum(0, dtype=np.int64)

    def look(self, live):
        super().look(live)
        if self.mute is not None:
            live[self.mute] = False
        if self.teacher is not None and not self.inside:  # called by learn_zones itself, at the start of a step
            self.teacher.step(live)
            super().look(live)

    def state(self):
        return [w.copy() for w in self.Z], self.zone.copy(), self.R

    def back(self, state):
        (*self.Z,), self.zone, self.R = [w.copy() for w in state[0]], state[1].copy(), state[2]
        self.sync()


class Teacher:
    def __init__(self, m, y, rng, price, sharp, pick, joint=True, trial=0, every=5):
        self.m, self.y, self.rng, self.price, self.pick, self.joint, self.trial, self.every = m, y, rng, price, pick, joint, trial, every
        self.R, self.now, self.last, self.tried, self.kept, self.first = m.R, 0, 0, 0, 0, []
        self.scale, self.prob, self.F = np.float32(sharp / (m.c.votes * P) ** .5), np.zeros((10, len(y)), np.float32), None
        m.teacher = self

    def objective(self, live):
        return softmax(self.m.rerun(live), self.y, self.scale, self.prob) + self.price * self.m.description(live)

    def wishes(self, live, z, relays):
        """What every code of these relays would gain at the positions of zone z, to first order: (relays, 2 d)"""
        m, c, E = self.m, self.m.c, len(self.y)
        d, n = c.d, c.at[-1]
        if self.F is None:
            self.F = m.X.transpose(2, 0, 1).astype(np.float32)
            self.space = np.zeros((1, n, E), np.uint8), np.zeros((1, n), np.uint8), np.zeros((1, n), np.int64), np.zeros((1, 10, E), np.int16), np.zeros((n, E), np.float32)
        # the relays are the first layer of a circuit without inputs, so that `effects` can flip them
        at, none, q = np.concatenate([[0], c.at]), np.zeros(d, np.int64), self.space[4]
        U, total = np.zeros((len(relays), d), np.float32), np.zeros((len(relays), 1), np.float32)
        for p in np.flatnonzero(m.zone == z):
            todo, gates = np.zeros(n, bool), live[p].copy()
            todo[relays], gates[:d] = live[p, relays], False
            effects(0, at, *(np.concatenate([none, w[p]]) for w in (m.A, m.B, m.T)), m.V[p], gates, todo, c.votes, 1, self.prob, self.y, self.scale, *self.space)
            e = q[relays] * todo[relays][:, None]
            U += e @ self.F[p].T
            total += e.sum(1, keepdims=True)
        return np.stack([U, total - U], 2).reshape(len(relays), -1)

    def plan(self, live, z, groups):
        """(gain with price, codes) of the best setting of every group"""
        m, code = self.m, self.m.codes()
        price = 0. if self.now - self.last < self.trial else self.price
        relays = m.group[groups]
        G, out = self.wishes(live, z, relays.ravel()).reshape(*relays.shape, -1), []
        for g, r, w in zip(groups, relays, G):
            choice = np.arange(w.shape[1])[:, None] if m.settings is None else m.settings[g]
            gain = w[np.arange(len(r)), choice].sum(1) - price * m.cost
            here = w[np.arange(len(r)), code[z, r]].sum()
            known = [code[o, r] for o in np.unique(m.zone) if o != z]  # a setting that another zone has is free
            if not any((k == code[z, r]).all() for k in known):
                here -= price * m.cost
            options = [(gain.max(), choice[gain.argmax()])] + [(w[np.arange(len(r)), k].sum(), k) for k in known]
            best = max(options, key=lambda o: o[0])
            out.append((best[0] - here, r, best[1]))
        return sorted((o for o in out if o[0] > 1e-3), key=lambda o: -o[0])

    def attempt(self, live, z, some):
        m = self.m
        r, k = (np.concatenate([o[i] for o in some]) for i in (1, 2))
        old = m.codes()[z, r]
        m.put(z, r, k)
        now = self.objective(live)
        self.tried += len(some)
        if now < self.before - 1e-3:
            self.before = now
            self.kept += len(some)
            return True
        m.put(z, r, old)
        return False

    def fit(self, live, z, sweeps=3, most=8):
        """Glasses for zone z and a circuit that stays: every group in turn, the best settings to first order evaluated for real"""
        m = self.m
        self.before = self.objective(live)
        for _ in range(sweeps * (self.pick > 0)):
            start = self.before
            for g in self.rng.permutation(np.flatnonzero(live[m.zone == z][:, m.group].any((0, 2)))):
                r = m.group[g]
                self.objective(live)  # wishes need the state as it is
                w = self.wishes(live, z, r)
                choice = np.arange(w.shape[1])[:, None] if m.settings is None else m.settings[g]
                for k in choice[np.argsort(-w[np.arange(len(r)), choice].sum(1))[:most]]:
                    if (k != m.codes()[z, r]).any():
                        self.attempt(live, z, [(0, r, k)])
            if self.before > start - 1:
                break
        self.objective(live)

    def step(self, live):
        m = self.m
        self.now += 1
        if m.R == 1 or not self.pick:  # a setting that all positions share would only rename the wires
            return
        if self.now % self.every and m.R == self.R:
            return
        m.sync()
        self.before = self.objective(live)
        if m.R > self.R:
            self.R, self.last = m.R, self.now
            if self.joint:
                z = m.R - 1
                some, n = self.plan(live, z, np.flatnonzero(live[m.zone == z][:, m.group].any((0, 2)))), 0
                size = len(some)
                while size and not n:
                    n = size * self.attempt(live, z, some[:size])
                    size //= 2
                self.first.append(f'{n} of {len(some)}')
                self.objective(live)
        if self.now % self.every:
            return
        z = self.rng.choice(np.unique(m.zone))
        groups = np.flatnonzero(live[m.zone == z][:, m.group].any((0, 2)))
        some = self.plan(live, z, self.rng.choice(groups, min(self.pick, len(groups)), replace=False))
        if some and not self.attempt(live, z, some) and len(some) > 1:
            for one in some:
                self.attempt(live, z, [one])


def turned(m, a, b, live):
    """Of the relays at work in both zones: share that is upside down in one against the other, exactly and up to one threshold"""
    up, code = ks.rule('upside')[0], m.codes()
    both = np.logical_and(*(live[m.zone == z][:, :m.d].any(0) for z in (a, b)))
    s, t, n = up[code[a] // 2], code[b] // 2, code[a] % 2 != code[b] % 2
    return both.sum(), ((s == t) & n)[both].mean(), ((UNIT[s] == UNIT[t]) & (abs(LEVEL[s] - LEVEL[t]) <= 1) & n)[both].mean(), ((s == t) & n)


def branch(m, t, W, y, rng, steps, options):
    """
    A trial after a division, because gates that already serve two zones hide a translation: whatever helps one of them
    disturbs a compromise. One branch learns on as usual. In the other only the largest zone votes for half of the
    steps, then its circuit is copied to the other zones, their glasses are fitted to it one zone after the other,
    and all learn together for the rest of the steps. The branch with the lower loss plus price is kept.
    """
    start, usual = m.state(), {**options, 'told': None}
    live = np.zeros((P, m.c.at[-1]), bool)
    ks.learn_zones(m, W, y, rng, steps, 8, **usual)
    one, ends = t.objective(live), [m.state()]
    m.back(start)
    size = np.bincount(m.zone)
    base, m.mute, m.teacher = size.argmax(), m.zone != size.argmax(), None
    ks.learn_zones(m, W, y, rng, steps // 2, 8, **{**options, 'told': m.zone.copy()})
    for z in np.argsort(-size):
        if z != base and size[z]:
            for w in m.Z:
                w[z] = w[base]
            m.mute = m.mute & (m.zone != z)
            m.sync()
            m.run(W)
            t.fit(live, z)
    m.mute, m.teacher, t.R = None, t, m.R
    middle = t.objective(live)
    fitted = m.deviations(live)
    ks.learn_zones(m, W, y, rng, steps - steps // 2, 8, **usual)
    two = t.objective(live)
    ends.append(m.state())
    m.back(ends[int(two < one)])
    t.R = m.R
    return f'trial: as usual {one:.0f}, largest zone first {two:.0f} ({fitted} settings fitted at half time, then {middle:.0f})'


def run(a):
    W, y, Wt, yt = zc.bits(a.curves, a.examples, a.data)
    rng, start, log = np.random.default_rng(a.seed), time.perf_counter(), []
    m = Relays(len(W), 10, a.gates // 4, 4, rng, a.zones, a.language)
    if a.language != 'none' or a.branch:
        t = Teacher(m, y, np.random.default_rng(1000 + a.seed), a.price, 1.4, a.relays or {'bits': 8, 'none': 0}.get(a.language, 2), not a.alone, a.trial, a.every)
    options, left = dict(price=a.price, inputs=.5, sharp0=1.4, sharp=1.4, log=log), a.steps
    if a.branch:
        ks.learn_zones(m, W, y, rng, a.begin, 8, **options)
        left, what = left - a.begin, 'no trial'
        if m.R > 1:
            what, left = branch(m, t, W, y, rng, a.branch, options), left - a.branch
    live = ks.learn_zones(m, W, y, rng, left, 8, **options)
    m.teacher, seconds = None, time.perf_counter() - start
    train, test = (100 * float((m.run(x).argmax(0) != z).mean()) for x, z in ((W, y), (Wt, yt)))
    v = ks.versions(m, live)
    count = np.array([len(np.unique(x[x >= 0])) for x in v.T])
    loss = softmax(m.run(W), y, np.float32(1 / (m.c.votes * P) ** .5), np.zeros((10, len(y)), np.float32))
    nats, extra = m.description(live), m.deviations(live)
    out = [f'{a.curves}, glasses: {a.language}, price {a.price:g} | seed {a.seed} | wrong: train {train:.1f}% test {test:.1f}% | loss {loss:.0f} | description {nats:.0f} nats, {extra * m.cost:.0f} of them for {extra} settings of relays',
           f'gates {(count > 0).sum()}, split {(count > 1).sum()}, different gates {count.sum()}', f'zones {len(np.unique(m.zone))} ' + ks.by_first(m.zone)]
    region = zc.truth(a.curves)
    if a.language != 'none':
        out.append(f'settings tried {t.tried}, kept {t.kept}, at the divisions {", ".join(t.first) or "none"}')
    code, own = m.codes(), 2 * ks.rule('upside')[0] + 1
    if a.language != 'none':
        names = dict(zip(m.zone, ks.by_first(m.zone)))
        use = {z: live[m.zone == z][:, :m.d].any(0) for z in names}
        out.append('glasses ' + ', '.join(f'{names[z]}: {100 * (code[z] == 2 * np.arange(m.d))[use[z]].mean():.0f}% as is {100 * (code[z] == own)[use[z]].mean():.0f}% turned' for z in sorted(names, key=names.get)))
    if a.branch:
        out.append(what)
    if a.curves in ('mirrored', 'aba'):
        out[2] += f', agree {ks.rand_index(m.zone[region >= 0], region[region >= 0]):.2f}'
        main = [np.bincount(m.zone[region == r]).argmax() for r in (0, 1)]
        n, exact, near, which = turned(m, *main, live)
        out.append(f'main zones {"one and the same" if main[0] == main[1] else "differ"}: of {n} relays at work in both {100 * exact:.0f}% exactly upside down, {100 * near:.0f}% up to one threshold')
        out.append('by filter ' + ', '.join(f'{k}{w} {100 * which[KIND == i].mean():.0f}%' for i, (k, w) in enumerate(ks.FILTERS)))
    print(' | '.join(out) + f' | {seconds:.0f} s', flush=True)


# ---------------------------------------------------------------- check

def plain(m, y, scale):
    """Loss and nats of what m.Z, m.zone, m.X and m.mute describe, computed anew by simple means"""
    c, d, K = m.c, m.d, m.c.K
    votes, gates, relays = np.zeros((10, len(y))), {}, {}
    for p in range(P):
        if m.mute is not None and m.mute[p]:
            continue
        z = m.zone[p]
        A, B, T = (w[z, :K] for w in m.Z)
        V = [m.X[m.Z[0][z, K + i], :, p].astype(int) ^ m.Z[2][z, K + i] for i in range(d)]
        for a, b, t in zip(A, B, T):
            V.append(t >> (V[a] + 2 * V[b]) & 1)
        for i, k in enumerate(range(c.at[-2], c.at[-1])):
            votes[i // c.votes] += 2 * V[k] - 1
        if z not in gates:
            on = np.zeros(c.at[-1], bool)
            on[c.at[-2]:] = True
            for k in range(c.at[-1] - 1, d - 1, -1):
                if on[k]:
                    t = [int(T[k - d]) >> i & 1 for i in range(4)]
                    on[A[k - d]] |= t[0] != t[1] or t[2] != t[3]
                    on[B[k - d]] |= t[0] != t[2] or t[1] != t[3]
            gates[z] = {g: (A[g], B[g], T[g]) for g in range(K) if on[d + g]}
            relays[z] = {i: tuple((m.Z[0][z, K + r], m.Z[2][z, K + r]) for r in group) for i, group in enumerate(m.group) if on[group].any()}
    v = votes * float(scale)
    loss = (np.log(np.exp(v - v.max(0)).sum(0)) + v.max(0) - v[y, np.arange(len(y))]).sum()
    beyond = lambda table, cost: sum(cost(i) * (len({t[i] for t in table.values() if i in t}) - 1) for i in set().union(*table.values()))
    nats = beyond(gates, lambda g: m.word[g]) + beyond(relays, lambda i: m.cost)
    return loss, nats + (P * np.log(len(np.unique(m.zone))) if nats else 0)


def check():
    W, y, _, _ = zc.bits('mirrored', 1200, 7)
    options, real = dict(price=.1, inputs=.5, sharp0=1.4, sharp=1.4), ks.softmax

    # 1. relays that stay as they are change nothing: the same run as with the zones alone
    ends = []
    for new in (False, True):
        rng = np.random.default_rng(1)
        m = Relays(len(W), 10, 40, 4, rng, 3, 'none') if new else ks.Zones(len(W), 10, 40, 4, rng, 3)
        ends.append((ks.learn_zones(m, W, y, rng, 60, 4, **options), m.zone, *(w[:, :m.c.K] for w in m.Z)))
    assert all((a == b).all() for a, b in zip(*ends)) and len(np.unique(ends[0][1])) > 1
    print('relays at rest: the same run as the zones alone')

    # 2. the language can say it: turning all units of the second half is the translation by hand
    up, no = ks.rule('upside')
    m = Relays(len(W), 10, 40, 4, np.random.default_rng(1), 3, 'turn')
    m.put(1, m.group.ravel(), m.settings[:, 1].ravel())
    assert (m.codes()[1] == 2 * up + no).all()
    m = Relays(len(W), 10, 40, 4, np.random.default_rng(1), 3, 'generic')
    for k, name in ((0, 'same'), (3, 'backwards'), (4, 'upside')):  # the rules of known_structure.py
        source, no = ks.rule(name)
        m.put(1, m.group.ravel(), m.settings[:, k].ravel())
        assert (m.codes()[1] == 2 * source + no).all(), name

    # 3. loss and description after every move, against a direct evaluation; 4. first-order gains against real ones
    W, y = W[:, :500], y[:500]
    for language in ('turn', 'generic', 'units', 'bits'):
        seen, worst, waiting = {}, [0., 0.], []
        rng = np.random.default_rng(1)
        m = Relays(len(W), 10, 40, 4, rng, 3, language)
        t = Teacher(m, y, np.random.default_rng(2), .1, 1.4, 4, every=2)
        last = [m.codes().copy(), m.zone.copy(), m.R, m.Z[0][:, :m.c.K].copy(), None]

        def compare(Z, y, scale, prob):
            loss = real(Z, y, scale, prob)
            now = [m.codes().copy(), m.zone.copy(), m.R, np.stack([w[:, :m.c.K] for w in m.Z]).copy(), None if m.mute is None else m.mute.copy()]
            differ = [not np.array_equal(a, b) for a, b in zip(now, last)]
            turned_now = (now[0][:, m.group] != last[0][:, m.group]).any((0, 2)).sum()
            kind = 'who votes' if differ[4] else 'division' if differ[2] else 'position' if differ[1] else 'gates' if differ[3] and not differ[0] else 'one relay group' if turned_now == 1 else 'several relay groups' if turned_now else 'none'
            waiting.append((kind, loss, *plain(m, y, scale)))
            last[:] = now
            return loss
        old = m.description

        def nats(live):
            n = old(live)
            if waiting:
                kind, loss, loss2, n2 = waiting.pop()
                assert abs(loss - loss2) < 1e-5 * loss2 and abs(n - n2) < 1e-6 * (1 + n2), (kind, loss, loss2, n, n2)
                worst[:] = max(worst[0], abs(loss - loss2) / loss2), max(worst[1], abs(n - n2))
                seen[kind] = seen.get(kind, 0) + 1
            return n
        m.description = nats
        ks.softmax = globals()['softmax'] = compare
        try:
            ks.learn_zones(m, W, y, rng, 12, 4, splits=(.4,), **options)  # divided at a fixed time
            most = t.fit.__func__
            t.fit = lambda live, z: most(t, live, z, 1, 1)
            print(language + ',', branch(m, t, W, y, rng, 20, options))
        finally:
            ks.softmax = globals()['softmax'] = real
        print('  evaluations equal a direct one:', ', '.join(f'{k} {n}' for k, n in sorted(seen.items())), f'(largest difference {worst[0]:.0e} of the loss, {worst[1]:.0e} nats)')
        assert {'gates', 'position', 'one relay group', 'who votes'} <= set(seen)

        # first order: flip ONE relay in ONE case. The sum of q over such cases is what `wishes` adds up
        live = np.zeros((P, m.c.at[-1]), bool)
        t.objective(live)
        z, tried = m.zone[0], 0
        relays = np.flatnonzero(live[m.zone == z][:, :m.d].any(0))[:6]
        G = t.wishes(live, z, relays)
        assert np.allclose(G[:, ::2] + G[:, 1::2], (G[:, :1] + G[:, 1:2]), atol=1e-2 * abs(G).max())
        q = np.zeros((len(relays), P, len(y)))
        for p in np.flatnonzero(m.zone == z):  # flip the relay at one position for all examples, and take the loss of every example
            for i, r in enumerate(relays):
                if not live[p, r]:
                    continue
                per = []
                for value in (0, 1):
                    V = [x.astype(int) for x in m.V[p, :m.d]]
                    V[r] = np.full(len(y), value)
                    for a, b, tab in zip(m.A[p], m.B[p], m.T[p]):
                        V.append(tab >> (V[a] + 2 * V[b]) & 1)
                    Z = m.count(m.S).astype(float) - m.S[p]
                    for k in range(m.c.at[-2], m.c.at[-1]):
                        Z[(k - m.c.at[-2]) // m.c.votes] += 2 * V[k] - 1
                    v = Z * float(t.scale)
                    per.append(np.log(np.exp(v - v.max(0)).sum(0)) + v.max(0) - v[y, np.arange(len(y))])
                q[i, p] = per[0] - per[1]
                tried += 1
        F = np.einsum('ipe,dep->id', q, m.X.astype(float))
        assert np.allclose(G[:, ::2], F, atol=1e-3 * abs(F).max())
        assert np.allclose(G[:, 1::2], q.sum((1, 2))[:, None] - F, atol=1e-3 * abs(F).max())
        print(f'  effects of flipping a relay over all its readers equal a separate evaluation ({tried} relays at positions)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--curves', default='mirrored', choices=list(zc.BORDERS))
    p.add_argument('--language', default='turn', choices=['none', 'bits', 'units', 'generic', 'turn'])
    p.add_argument('--price', type=float, default=.1)
    p.add_argument('--relays', type=int, default=0, help='groups of relays looked at per step; 0: 8 bits, or 2 units')
    p.add_argument('--every', type=int, default=5, help='relays are looked at in every n-th step')
    p.add_argument('--alone', action='store_true', help='no joint proposal after a division')
    p.add_argument('--trial', type=int, default=0, help='steps after a division in which proposals ignore the price')
    p.add_argument('--begin', type=int, default=100, help='with --branch: steps before the trial')
    p.add_argument('--branch', type=int, default=0, help='steps of the trial, 0: none')
    p.add_argument('--zones', type=int, default=5)
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--gates', type=int, default=2048)
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    check() if a.mode == 'check' else run(a)
