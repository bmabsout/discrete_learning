"""
Can the structure gradient find structure that we know is there?

The curves of MNIST-1D are read through windows of 8 at 33 positions, and at every position one of a few
RULES changes the prepared bits. A rule is an exact signed permutation of the bits, the same for the whole
window. So any circuit for one rule becomes a circuit for another by renaming wires, without any new error,
and the true structure is known: which positions belong together, that exactly the gates reading changed bits
need a second version, and the error that is reachable (that of one circuit on the task with one rule).

  one       one rule everywhere (control)
  border    A, then upside down, from a hidden place on
  three     A, upside down, backwards
  aba       A, upside down, A again
  detail    A, then only the slopes over neighbours (one of seven filters) turned upside down

METHODS. learned, late, free, fixed, types: discover_sharing.py with other options. zones: new, see learn_zones.
told: as zones, with the true regions given. place: one circuit for all positions, which can read where it is.

  python known_structure.py check
  python known_structure.py rules                        how much does a rule change?
  python known_structure.py learn --task aba --method zones --seed 1
"""
import argparse
import time

import numpy as np
from numba import get_num_threads

import discover_sharing as ds
from input_bits import curves, encode, window_bits
from shared_scaling import effects, softmax

FILTERS = [('levels', 1), ('slope', 2), ('slope', 4), ('slope', 6), ('compare', 3), ('compare', 4), ('compare', 5)]
ENCODING, BINS, WINDOW, P = 'levels:16+slope:16:1,2,3+compare:16:2,3,4', 16, 8, 33


def rule(name):
    """(source of every bit, whether it is inverted)"""
    source, invert, start = [], [], 0
    for i, (kind, width) in enumerate(FILTERS):
        n = WINDOW - width + 1
        k, o = (x.ravel() for x in np.meshgrid(np.arange(BINS), np.arange(n), indexing='ij'))
        # x -> -x turns "above threshold k" into "not above threshold 15 - k". Backwards does so for differences
        turn = name == 'upside' or (name == 'backwards' and kind != 'levels') or (name == 'detail' and i == 1)
        back = name == 'backwards'
        source.append(start + (BINS - 1 - k if turn else k) * n + (n - 1 - o if back else o))
        invert.append(np.full(len(k), turn))
        start += BINS * n
    return np.concatenate(source), np.concatenate(invert).astype(np.uint8)


def regions(task, seed):
    """Region of every position and the rule of every region. Borders are drawn, not close to the middle or an end"""
    rng = np.random.default_rng(7000 + seed)
    if task == 'one':
        return np.zeros(P, int), ['same']
    if task in ('border', 'detail'):
        b = rng.choice([8, 9, 10, 11, 12, 13, 20, 21, 22, 23, 24, 25])
        return (np.arange(P) >= b).astype(int), ['same', 'upside' if task == 'border' else 'detail']
    b, c = rng.integers(8, 13), rng.integers(20, 25)
    r = (np.arange(P) >= b).astype(int) + (np.arange(P) >= c)
    return (r % 2, ['same', 'upside']) if task == 'aba' else (r, ['same', 'upside', 'backwards'])


def bits(examples, data):
    x, y, xt, yt = curves(examples, data)
    out = []
    for b in encode(ENCODING, x, (x, xt)):
        w, n = window_bits(b, WINDOW, 1)
        assert n == P
        out.append(w.reshape(len(w), -1, P))
    return out[0], y, out[1], yt


def apply(W, region, rules):
    out = np.empty_like(W)
    for r, name in enumerate(rules):
        source, invert = rule(name)
        out[:, :, region == r] = W[source][:, :, region == r] ^ invert[:, None, None]
    return out


# ---------------------------------------------------------------- one structure for many gates

def partitions(items):
    """All ways to divide the items into groups"""
    if not items:
        yield []
        return
    for rest in partitions(items[1:]):
        yield [[items[0]]] + rest
        for i in range(len(rest)):
            yield rest[:i] + [[items[0]] + rest[i]] + rest[i + 1:]


class Zones(ds.Shared):
    """
    Every position belongs to a zone, and this one division holds for all gates. A gate has one version for each
    group of zones; all versions but one cost their description, once and not at every position again.
    """

    def __init__(self, d, J, width, depth, rng, most):
        super().__init__(d, J, width, depth, P, rng)
        self.zone, self.R, self.most = np.zeros(P, int), 1, most
        self.Z = [np.repeat(w[P:P + 1], most, 0) for w in (self.A, self.B, self.T)]
        self.sync()

    def sync(self):
        for w, z in zip((self.A, self.B, self.T), self.Z):
            w[:P] = z[self.zone]

    def description(self, live):
        used = np.unique(self.zone)
        first = [np.flatnonzero(self.zone == z)[0] for z in used]
        use = live[first][:, self.c.d:]
        total = np.zeros(self.c.K)
        for i in range(1, len(used)):  # a version counts where no earlier zone has the same
            new = use[i].copy()
            for j in range(i):
                new &= ~(use[j] & np.logical_and.reduce([w[used[i]] == w[used[j]] for w in self.Z]))
            total += new & use[:i].any(0)
        return float((total * self.word).sum() + (P * np.log(len(used)) if total.any() else 0))


def divide(G, members):
    """Two groups of positions by the main direction in which their gradients differ, and how clear it is"""
    K = G[np.ix_(members, members)]
    n = np.sqrt(np.maximum(np.diag(K), 1e-9))
    K = K / n / n[:, None]
    H = np.eye(len(K)) - 1 / len(K)
    value, vector = np.linalg.eigh(H @ K @ H)
    v = vector[:, -1]
    best, cut = np.inf, 0
    s = np.sort(v)  # the cut that leaves the least spread on both sides
    for i in range(2, len(s) - 1):
        spread = ((s[:i] - s[:i].mean()) ** 2).sum() + ((s[i:] - s[i:].mean()) ** 2).sum()
        if spread < best:
            best, cut = spread, (s[i - 1] + s[i]) / 2
    return members[v > cut], value[-1] * (1 - best), v


def evidence(x, step, worth, recent=0):
    """Mean gain of separate versions, that of the common one, how many standard errors the gain is above `worth`, and from
    how many gates. x: (gain, common, step) of every gate looked at. With `recent` only the last so many steps count"""
    gain, common, at = np.array(x).T
    if recent:
        gain, common = gain[at >= step - recent], common[at >= step - recent]
    if not len(gain):
        return 0., 0., -np.inf, gain
    return gain.mean(), common.mean(), (gain.mean() - worth) / (gain.std() / len(gain) ** .5 + 1e-9), gain


def learn_zones(m, X, y, rng, steps, pick, wires=128, price=.3, inputs=.5, told=None, splits=None, tries=2, sure=3., sharp0=.03, sharp=1., worth=1., recent=0, first=0, log=None):
    """
    Moves for a gate: the best way to divide the zones into groups with a version each, for the same candidate wires.
    A new zone comes from the gradients: for a shared gate, which other wire and table would help is a vector at every
    position. Positions under the same rule want the same, so the vectors' products, added up over gates and steps, show
    the groups. No order of the positions is used. A new zone starts as a copy, so it is free until gates differ.
    Then, every step, `tries` positions try another zone for real.

    When to divide a zone: by evidence. The division is proposed by earlier steps. In the present step the best versions
    for its two sides, and the best common one, are chosen on one half of the examples and compared on the other half.
    A zone is divided once the gain of separate versions, over gates and at least 30 steps, is `sure` standard errors above
    `worth` nats. With `recent` only the gains of the last so many steps count, not all since the last division, so that
    early steps, with other proposals and other circuits, are forgotten. Before step `first` no zone is divided; the evidence is
    collected all the same. With `splits` (shares of the steps) it happens at fixed times instead.
    """
    c, E, n = m.c, X.shape[1], get_num_threads()
    d, at, K, J = c.d, c.at, c.K, c.J
    live, prob = np.zeros((P, at[-1]), bool), np.zeros((J, E), np.float32)
    D, moved, queue, shift = np.zeros((n, at[-1], E), np.uint8), np.zeros((n, at[-1]), np.uint8), np.zeros((n, at[-1]), np.int64), np.zeros((n, J, E), np.int16)
    q, G, when = np.zeros((K, E), np.float32), np.zeros((P, P)), None if splits is None else [int(s * steps) for s in splits]
    since, gains, sides = 0, {}, {}
    if told is not None:
        m.zone, m.R, when, tries = told.copy(), told.max() + 1, [], 0
        m.sync()
    m.run(X)

    def draw(below, size):
        from_gates = (rng.random(size) >= inputs) & (np.asarray(below) > d)
        return np.where(from_gates, rng.integers(d, np.maximum(below, d + 1), size), rng.integers(0, d, size))
    scale = 0
    def objective():
        return softmax(m.rerun(live), y, scale, prob) + price * m.description(live)
    for step in range(steps):
        scale = np.float32(sharp0 * (sharp / sharp0) ** min(1., step / steps / .8) / (c.votes * P) ** .5)
        due = None
        if when is None and m.R < m.most:
            if step - since >= 30 and (step - since) % 10 == 0:
                for z, x in gains.items():
                    mean, base, t, x = evidence(x, step, worth, recent)
                    if z in sides and len(x) >= 40:
                        if log is not None and ((step - since) % 50 == 0 or step - since == 30):
                            log.append((step, t, m.zone * 2 + np.isin(np.arange(P), sides[z]), f'zone {z}: gain {mean:.2f} on {base:.2f}, pays {100 * (x > price * m.word.mean()).mean():.0f}%, {len(x)}'))
                        if t > sure and step >= first and (due is None or t > due[1]):
                            due = z, t
            if step - since >= 20:  # proposals from all steps so far, renewed now and then
                if (step - since) % 10 == 0:
                    sides = {z: divide(G, np.flatnonzero(m.zone == z))[0] for z in range(m.R) if (m.zone == z).sum() >= 6}
        elif when and step in when and m.R < m.most:
            found = [(divide(G, np.flatnonzero(m.zone == z)), z) for z in range(m.R) if (m.zone == z).sum() >= 6]
            (_, clear, _), z = max(found, key=lambda f: f[0][1])
            due = z, clear
        if due:
            z, clear = due
            new = divide(G, np.flatnonzero(m.zone == z))[0]
            for w in m.Z:
                w[m.R] = w[z]
            m.zone[new] = m.R
            m.R += 1
            G[:], since, gains, sides = 0, step, {}, {}
            if log is not None:
                log.append((step, clear, m.zone.copy(), 'DIVIDED'))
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
            effects(d, at, m.A[p], m.B[p], m.T[p], m.V[p], live[p], todo, c.votes, 1, prob, y, scale, D, moved, queue, shift, q)
            e_at[p] = q[gates]
        plans = []
        for i, g in enumerate(gates):
            side = rng.integers(2)
            W, O = (m.Z[0], m.Z[1]) if side == 0 else (m.Z[1], m.Z[0])
            work = np.flatnonzero(live[:, d + g])
            zones = list(np.unique(m.zone[work]))
            others, cand = np.unique(O[zones, g]), np.concatenate([W[zones, g], draw(c.below[g], wires)])
            F = {z: np.zeros((len(others), len(cand), 4), np.float32) for z in zones}
            for k, o in enumerate(others):
                Q = np.stack([ds.quadrants(m.V[p], cand, m.V[p][o], e_at[p, i]) for p in work])
                for z in zones:
                    F[z][k] = Q[m.zone[work] == z].sum(0)
                if (when is None or when) and m.R < m.most:
                    for z in zones:
                        if O[z, g] != o:  # every zone is looked at with the other wire that it has
                            continue
                        mine = m.zone[work] == z
                        f = Q[mine].reshape(mine.sum(), -1)
                        S, at_z = f @ f.T, work[mine]
                        G[np.ix_(at_z, at_z)] += S / max(np.trace(S), 1e-9)
                        a = np.isin(at_z, sides.get(z, []))
                        if when is not None or a.sum() < 2 or (~a).sum() < 2:
                            continue
                        half, gain, common = rng.random(E) < .5, 0., 0.
                        H = np.stack([ds.quadrants(m.V[p], cand, m.V[p][o], np.where(half, e_at[p, i], np.float32(0))) for p in at_z])
                        now = zones.index(z) * 16 + (m.Z[2][z, g] if side == 0 else ds.swap(m.Z[2][z, g]))  # what the gate does
                        for one, two in ((H, Q[mine] - H), (Q[mine] - H, H)):
                            (a1, b1), (a2, b2) = (((x[a].sum(0) @ ds.TABLES).ravel(), (x[~a].sum(0) @ ds.TABLES).ravel()) for x in (one, two))
                            both = (a2 + b2)[(a1 + b1).argmax()]
                            gain, common = gain + a2[a1.argmax()] + b2[b1.argmax()] - both, common + both - (a2 + b2)[now]
                        gains.setdefault(z, []).append((gain, common, step))
            groups, best = {}, (-np.inf, None)
            for part in partitions(zones):
                value = -price * m.word[g] * (len(part) - 1)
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
                m.zone[p] = to + (to >= was)
                m.sync()
                now = objective()
                if now < before - .1:
                    before = now
                else:
                    m.zone[p] = was
                    m.sync()
    m.rerun(live)
    return live


# ---------------------------------------------------------------- against the truth

def rand_index(a, b):
    """Adjusted Rand index: 1 the same grouping, 0 as alike as by chance"""
    a, b = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    N = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(N, (a, b), 1)
    two = lambda x: (x * (x - 1) / 2).sum()
    both, x, y = two(N), two(N.sum(1)), two(N.sum(0))
    chance = x * y / two(np.array([len(a)]))
    return 1. if x == y == both else (both - chance) / ((x + y) / 2 - chance)


def versions(m, live):
    """For every gate its version at every position (-1 where it is not at work), equal numbers for equal gates"""
    c, out = m.c, np.full((P, m.c.K), -1)
    use = live[:, c.d:]
    A, B, T = m.A[:P], m.B[:P], m.T[:P]
    bit = [T >> i & 1 for i in range(4)]
    on_a, on_b = (bit[0] != bit[1]) | (bit[2] != bit[3]), (bit[0] != bit[2]) | (bit[1] != bit[3])
    A, B = np.where(on_a, A, 0), np.where(on_b, B, 0)  # a wire that the table ignores means nothing
    flip = A > B  # nor does the order of the two wires
    a, b, t = np.where(flip, B, A), np.where(flip, A, B), np.where(flip, ds.swap(T), T)
    code = (a.astype(np.int64) * 100000 + b) * 16 + t
    for g in np.flatnonzero(use.any(0)):
        w = use[:, g]
        out[w, g] = np.unique(code[w, g], return_inverse=True)[1]
    return out


def changed_bits(rules):
    """bits (inputs) that differ between rules, as a table (rules, bits) of what is read"""
    return np.stack([rule(r)[0] * 2 + rule(r)[1] for r in rules])


def needed(m, live, region, rules):
    """Extra versions of the gates at work if the most common circuit were kept and only wires renamed: the true structure"""
    c, table = m.c, changed_bits(rules)
    reads = np.concatenate([table, np.repeat(np.arange(table.shape[1], c.at[-1])[None] * 2, len(rules), 0)], 1)
    row = int(np.argmax(live[:, c.d:].sum(1)))
    count = np.zeros(c.K, int)
    for g in np.flatnonzero(live[row, c.d:]):
        q = ds.kind(m.T[row, g])
        pair = [(reads[r, m.A[row, g]] if q & 1 else 0, reads[r, m.B[row, g]] if q & 2 else 0) for r in range(len(rules))]
        count[g] = len(set(pair)) - 1
    return count


def measure(m, live, region, rules):
    v, word = versions(m, live), m.word
    count = np.array([len(np.unique(x[x >= 0])) for x in v.T])
    split, need = np.flatnonzero(count > 1), needed(m, live, region, rules)
    use = (count > 0).sum()
    index = [rand_index(v[v[:, g] >= 0, g], region[v[:, g] >= 0]) for g in split if len(np.unique(region[v[:, g] >= 0])) > 1]
    same = np.zeros((P, P, 2))
    for g in split:
        w = v[:, g] >= 0
        both = w[:, None] & w
        same[..., 0] += both & (v[:, g][:, None] == v[:, g])
        same[..., 1] += both
    np.einsum('iij->ij', same)[:] = 0
    inside = region[:, None] == region
    share = lambda k: 100 * same[k][:, 0].sum() / max(1, same[k][:, 1].sum())
    # how often each position differs from the version that most positions use
    odd = [int(sum(v[p, g] >= 0 and v[p, g] != np.bincount(v[v[:, g] >= 0, g]).argmax() for g in split)) for p in range(P)]
    return dict(gates=int(use), split=len(split), extra=int((count - 1)[split].sum()), need=int(need.sum()), need_gates=int((need > 0).sum()),
                index=float(np.mean(index)) if index else float('nan'), inside=share(inside), across=share(~inside) if len(rules) > 1 else float('nan'),
                nats=float(((count - 1) * word)[split].sum()), need_nats=float((need * word).sum()), odd=odd)


def by_first(x):
    """Names in the order in which they appear"""
    names = {}
    return ''.join(names.setdefault(i, 'ABCDEFG'[len(names)]) for i in x)


def run(a):
    W, y, Wt, yt = bits(a.examples, a.data)
    region, rules = regions(a.task, a.seed)
    W, Wt = np.ascontiguousarray(apply(W, region, rules)), np.ascontiguousarray(apply(Wt, region, rules))
    if a.method == 'place':  # bit t: the window is at position t + 1 or later
        after = (np.arange(P) > np.arange(P - 1)[:, None]).astype(np.uint8)
        W, Wt = (np.concatenate([w, np.broadcast_to(after[:, None], (P - 1, w.shape[1], P))]) for w in (W, Wt))
    rng, start, log = np.random.default_rng(a.seed), time.perf_counter(), []
    if a.method in ('zones', 'told'):
        m = Zones(len(W), 10, a.gates // 4, 4, rng, a.zones if a.method == 'zones' else len(rules))
        live = learn_zones(m, W, y, rng, a.steps, a.pick, price=a.price, told=region if a.method == 'told' else None, splits=a.splits, tries=a.tries, sure=a.sure, worth=a.worth, recent=a.recent, first=a.first, sharp0=a.sharp0, sharp=a.sharp, log=log)
    else:
        m = ds.Shared(len(W), 10, a.gates // 4, 4, P, rng, 2 if a.method == 'types' else 0)
        m.free, m.types = True, a.method == 'types'
        if a.method in ('fixed', 'place'):
            m.may[:] = False
        price = 0. if a.method in ('late', 'free') else a.price
        live = ds.learn(m, W, y, rng, a.steps, a.pick, price=price, sharp0=a.sharp0, sharp=a.sharp, together=a.method != 'free', release=.75 if a.method == 'late' else None, inputs=.5, single=True)
    train, test = (100 * float((m.run(x).argmax(0) != z).mean()) for x, z in ((W, y), (Wt, yt)))
    loss = softmax(m.run(W), y, np.float32(1 / (m.c.votes * P) ** .5), np.zeros((10, len(y)), np.float32))
    r, own = measure(m, live, region, rules), m.description(live)
    print(f'{a.task} {a.method} seed {a.seed} | wrong: train {train:.1f}% test {test:.1f}% | loss {loss:.0f} | gates {r["gates"]}, split {r["split"]} of {r["need_gates"]} needed | extra versions {r["extra"]} of {r["need"]} needed'
          f' | nats: paid {own:.0f}, once each {r["nats"]:.0f}, true {r["need_nats"]:.0f} | agreement of split gates {r["index"]:.2f}, same version inside a region {r["inside"]:.0f}% across {r["across"]:.0f}%'
          + (f' | zones agree {rand_index(m.zone, region):.2f}' if a.method == 'zones' else '')
          + f' | {time.perf_counter() - start:.0f} s')
    print('true  ' + by_first(region))
    if a.method == 'zones':
        for s, clear, z, what in log:
            print(f'at {s:4} {by_first(z)} clear {clear:.2f} agree {rand_index(z, region):.2f} {what}')
        print('zones ' + by_first(m.zone))
    print('odd ' + ' '.join(map(str, r['odd'])), flush=True)


def strength(a):
    """Is a rule a real change? One circuit learned on plain curves, then read through each rule. And are the rules what they are called?"""
    W, y, Wt, yt = bits(a.examples, a.data)
    x, _, xt, _ = curves(a.examples, a.data)
    rng = np.random.default_rng(a.seed)
    m = Zones(len(W), 10, a.gates // 4, 4, rng, 1)
    learn_zones(m, W, y, rng, a.steps, a.pick, splits=(), sharp0=a.sharp0, sharp=a.sharp)
    whole = np.zeros(P, int)
    real = {}
    for name, z in (('upside', -xt), ('backwards', xt[:, ::-1].copy())):
        b, _ = window_bits(encode(ENCODING, x, (z,))[0], WINDOW, 1)
        b = b.reshape(len(b), -1, P)
        real[name] = b if name == 'upside' else b[:, :, ::-1]
    for name in ('same', 'upside', 'backwards', 'detail'):
        t = apply(Wt, whole, [name])
        line = f'{name:9} changes {100 * (t != Wt).mean():4.1f}% of bits | one circuit from plain curves: {100 * (m.run(t).argmax(0) != yt).mean():.1f}% wrong'
        if name in real:
            line += f' | equal to the bits of the really changed curve: {100 * (t == real[name]).mean():.1f}%, error on those {100 * (m.run(np.ascontiguousarray(real[name])).argmax(0) != yt).mean():.1f}%'
        print(line, flush=True)


def check():
    rng = np.random.default_rng(0)
    for name in ('same', 'upside', 'backwards', 'detail'):  # every rule undoes itself
        s, i = rule(name)
        x = rng.integers(0, 2, len(s)).astype(np.uint8)
        assert ((x[s] ^ i)[s] ^ i == x).all() and len(set(s)) == len(s) == 608
    assert len(list(partitions([0, 1, 2]))) == 5
    # a circuit rewired for another rule gives the same votes: the truth that all is compared with
    X = rng.integers(0, 2, (608, 50, P)).astype(np.uint8)
    region, rules = regions('three', 1)
    m = Zones(608, 10, 64, 4, rng, 3)
    plain = m.run(X)
    m.zone, m.R = region.copy(), 3
    for r, name in enumerate(rules):
        s, inv = rule(name)
        for side in (0, 1):
            w = m.Z[side][r]
            t = m.Z[2][r]
            isin = w < 608
            turned = np.zeros(len(w), bool)
            turned[isin] = inv[w[isin]] == 1
            w[isin] = s[w[isin]]
            t[turned] = [sum(((int(v) >> (k ^ (1 << side))) & 1) << k for k in range(4)) for v in t[turned]]
    m.sync()
    assert (m.run(apply(X, region, rules)) == plain).all()
    live = np.zeros((P, m.c.at[-1]), bool)
    m.look(live)
    r = measure(m, live, region, rules)
    # agreement can be a little below 1: a few gates are the same in two of the three regions
    assert r['index'] > .95 and r['inside'] == 100 and r['extra'] == r['need'] and abs(r['nats'] - r['need_nats']) < 1e-6, r
    # after learning, the stored state equals a separate evaluation
    y = rng.integers(0, 10, 50)
    live = learn_zones(m := Zones(608, 10, 64, 4, rng, 3), X, y, rng, 60, 4, splits=(.1, .3))
    S = m.count(m.S)
    assert (S == m.run(X)).all() and all((m.A[p] == m.Z[0][m.zone[p]]).all() for p in range(P)) and m.R == 3
    # evidence: by default all steps count, with `recent` early ones are forgotten, and a window over everything changes nothing
    old = [(g, 1., s) for s in range(100) for g in (-1., 0., 1.)] + [(g, 2., s) for s in range(100, 150) for g in (1., 2., 3.)]
    mean, base, t, x = evidence(old, 150, 1.)
    g = np.array(old)[:, 0]
    assert len(x) == 450 and mean == g.mean() and t == (g.mean() - 1) / (g.std() / 450 ** .5 + 1e-9) and t < 0
    mean, base, t, x = evidence(old, 150, 1., 50)
    assert len(x) == 150 and mean == base == 2 and t > 3 and evidence(old, 300, 1., 50)[2] == -np.inf
    assert evidence(old, 150, 1., 150)[:3] == evidence(old, 150, 1.)[:3]
    region, rules = regions('aba', 1)  # in learning: long enough a window is the default, a short one is not
    X = apply(np.repeat(rng.integers(0, 2, (608, 300, 1)), P, 2).astype(np.uint8), region, rules)
    y, out = X[0, :, 0] + 2 * X[1, :, 0], []
    for recent in (0, 1000, 20):
        log = []
        learn_zones(m := Zones(608, 10, 64, 4, np.random.default_rng(1), 3), X, y, np.random.default_rng(1), 120, 4, sharp0=1.4, sharp=1.4, recent=recent, log=log)
        out.append(([(s, t, tuple(z), what) for s, t, z, what in log], [w.tobytes() for w in m.Z]))
    assert out[0] == out[1] and out[0][0] and out[2][0] != out[0][0]
    def looked(first):  # when zones were divided, and the circuit
        log = []
        learn_zones(m := Zones(608, 10, 64, 4, np.random.default_rng(1), 3), X, y, np.random.default_rng(1), 120, 4, sharp0=1.4, sharp=1.4, worth=0., first=first, log=log)
        return [s for s, _, _, what in log if what == 'DIVIDED'], [w.tobytes() for w in m.Z]
    now = looked(0)  # a later first look changes nothing until then, and delays the first division if there was one before
    assert now == looked(now[0][0]) and looked(now[0][0] + 1)[0][0] == now[0][0] + 10
    print('rules undo themselves, a rewired circuit votes the same and is measured as the truth, zones stay consistent, recent evidence forgets early steps, a later first look delays the first division, both off by default')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'rules', 'learn'])
    p.add_argument('--task', default='border', choices=['one', 'border', 'three', 'aba', 'detail'])
    p.add_argument('--method', default='zones', choices=['learned', 'late', 'free', 'fixed', 'types', 'zones', 'told', 'place'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--gates', type=int, default=1024)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--pick', type=int, default=8)
    p.add_argument('--price', type=float, default=.3)
    p.add_argument('--sharp0', type=float, default=1.4, help='how sharply votes count at the start')
    p.add_argument('--sharp', type=float, default=1.4, help='and from 80%% of the steps on')
    p.add_argument('--zones', type=int, default=5, help='at most so many')
    p.add_argument('--splits', type=float, nargs='*', help='a new zone after these shares of the steps, not by evidence')
    p.add_argument('--sure', type=float, default=3., help='standard errors of evidence for a new zone')
    p.add_argument('--worth', type=float, default=1., help='nats per gate that a new zone must gain')
    p.add_argument('--recent', type=int, default=0, help='judge a new zone by the last so many steps, 0: by all since the last')
    p.add_argument('--first', type=int, default=0, help='no new zone by evidence before this step')
    p.add_argument('--tries', type=int, default=2, help='positions that try another zone, per step')
    p.add_argument('--seed', type=int, default=1, help='of the circuit and of the borders')
    a = p.parse_args()
    {'check': check, 'rules': lambda: strength(a), 'learn': lambda: run(a)}[a.mode]()
