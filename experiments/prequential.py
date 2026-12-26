"""
The prequential code: how many nats do the labels cost if every block of curves is predicted by a model learned on
the curves before it? No price for gates, no sampling, and it is a real code. Can it choose the structure?

Tasks and learner are those of known_structure.py. The structures compared for the same curves in the same order:
  one       one circuit at all positions
  told      the true regions; a gate may have a version for each group of regions
  separate  the true regions, each with a circuit of its own
  wrong     as told with borders in the wrong place (task one: with a border)
  each      a circuit for every position
  net, cnn  networks on the same bits
  windows   a network that reads the same windows as the circuit and adds up its votes over the positions
Calibration: a mixture over 24 scales of the counts (0 = guessing), whose weights only know labels already paid for. Their
steps are a factor 1.37: a circuit whose best scale lies between two of them pays up to about 16 nats per 2000 labels more
(images, votes_to_nats.py). --finer 8 puts 8 steps where one was. The default stays 1: older results were paid with it.

  python prequential.py check
  python prequential.py run --task aba --structure told --data 7 --order 1 --examples 2000
"""
import argparse
import os
import sys
import time

import numpy as np
from numba import get_num_threads

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.environ.get('EXPERIMENTS', HERE)]
import discover_sharing as ds
import known_structure as ks
from shared_scaling import effects, softmax

P, J = ks.P, 10
SCALES = np.concatenate([[0.], np.geomspace(.02, 20, 23)])  # times the usual unit of the counts


def finer_scales(finer):
    """SCALES with every step cut into so many equal ones; the old scales stay among them"""
    return SCALES if finer == 1 else np.concatenate([[0.], np.geomspace(.02, 20, 22 * finer + 1)])


def difference(one, two):
    """
    Nats of the same labels under two codes, one minus two, and the standard error of that sum over labels. Beyond 2 of them
    is a decision about these two circuits; how much circuits of one kind differ among each other is not in it
    """
    d = np.asarray(one, float) - np.asarray(two, float)
    return float(d.sum()), float(d.std(ddof=1) * len(d) ** .5)


def ends(examples, first=20, factor=2.):
    """Where blocks end: 20, 40, ... and always 2000, 4000, 8000, so that runs with more examples contain those with fewer"""
    out, n = [], float(first)
    while n < 2000:
        out.append(int(round(n)))
        n *= factor
    if out[-1] > 2000 / 1.2:
        out.pop()
    big = [2000]
    while big[-1] * factor <= 8000.5:
        big.append(int(round(big[-1] * factor)))
    return [e for e in out + big if e < examples] + [examples]


class Mixture:
    """Bayes over the scales. A block starts from half uniform, half the weights at the end of the last one"""

    def __init__(self, finer=1):
        self.finer, self.scales = finer, finer_scales(finer)
        self.w = np.full(len(self.scales), 1 / len(self.scales))

    def table(self, Z, y):
        """ln p of the true class (scales, examples) for the counts Z (classes, examples), already in their unit"""
        L = self.scales[:, None, None] * Z[None]
        L = L - L.max(1, keepdims=True)
        return np.take_along_axis(L, y[None, None], 1)[:, 0] - np.log(np.exp(L).sum(1))

    def pay(self, Z, y):
        """Nats for the labels y in turn, each scale weighted by what it said about the labels before"""
        start = np.log(.5 * self.w + .5 / len(self.scales))
        L = self.table(Z, y)
        total = np.concatenate([start[:, None], start[:, None] + np.cumsum(L, 1)], 1)
        top = total.max(0)
        mix = top + np.log(np.exp(total - top).sum(0))
        self.w = np.exp(total[:, -1] - top[-1])
        self.w /= self.w.sum()
        return mix[:-1] - mix[1:]

    def expect(self, Z, y, size):
        """Mean nats on other curves, paid as blocks of this size that all start from the present weights"""
        size, out = min(size, len(y)), []
        for i in range(0, len(y) - size + 1, size):
            other = Mixture(self.finer)
            other.w = self.w
            out.append(other.pay(Z[:, i:i + size], y[i:i + size]).mean())
        return float(np.mean(out))


# ---------------------------------------------------------------- the circuit

def learn(m, X, y, rng, steps, pick=8, wires=128, price=0., inputs=.5, sharp=1.4, separate=False):
    """learn_zones of known_structure.py with the regions given. separate: every region has gates of its own"""
    c, E, n = m.c, X.shape[1], get_num_threads()
    d, at, K = c.d, c.at, c.K
    live, prob = np.zeros((P, at[-1]), bool), np.zeros((J, E), np.float32)
    D, moved, queue, shift = np.zeros((n, at[-1], E), np.uint8), np.zeros((n, at[-1]), np.uint8), np.zeros((n, at[-1]), np.int64), np.zeros((n, J, E), np.int16)
    q, scale = np.zeros((K, E), np.float32), np.float32(sharp / (c.votes * P) ** .5)
    m.sync()
    m.run(X)

    def draw(below, size):
        gates = (rng.random(size) >= inputs) & (np.asarray(below) > d)
        return np.where(gates, rng.integers(d, np.maximum(below, d + 1), size), rng.integers(0, d, size))
    objective = lambda: softmax(m.rerun(live), y, scale, prob) + (price * m.description(live) if price else 0.)
    for step in range(steps):
        m.look(live)
        if separate:
            for z in range(m.R):
                dead = np.flatnonzero(~live[m.zone == z][:, d:].any(0))
                m.Z[0][z, dead], m.Z[1][z, dead], m.Z[2][z, dead] = draw(c.below[dead], len(dead)), draw(c.below[dead], len(dead)), rng.integers(1, 15, len(dead))
        else:
            dead = np.flatnonzero(~live[:, d:].any(0))
            m.Z[0][:, dead], m.Z[1][:, dead], m.Z[2][:, dead] = draw(c.below[dead], len(dead)), draw(c.below[dead], len(dead)), rng.integers(1, 15, len(dead))
        m.sync()
        before = objective()
        if before < .02 * E ** .5:  # nothing left to learn
            break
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
            if separate:  # each region looks only at its own wires and at new ones of its own
                versions = []
                for z in zones:
                    cand = np.concatenate([W[z:z + 1, g], draw(c.below[g], wires)])
                    U = sum(ds.quadrants(m.V[p], cand, m.V[p][O[z, g]], e_at[p, i]) for p in work[m.zone[work] == z]) @ ds.TABLES
                    w = np.unravel_index(U.argmax(), U.shape)
                    versions.append(([z], O[z, g], cand[w[0]], w[1]))
                plans.append((g, side, versions))
                continue
            others, cand = np.unique(O[zones, g]), np.concatenate([np.unique(W[zones, g]), draw(c.below[g], wires)])
            F = {z: np.stack([sum(ds.quadrants(m.V[p], cand, m.V[p][o], e_at[p, i]) for p in work[m.zone[work] == z]) for o in others]) for z in zones}
            groups, best = {}, (-np.inf, None)
            for part in ks.partitions(zones):
                value = -max(price, 1e-6) * m.word[g] * (len(part) - 1)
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
    return live


def wrong_map(region, seed):
    """As many runs in the same order of rules, every border 6 to 8 places away. Without a border: one at 16"""
    borders = np.flatnonzero(np.diff(region)) + 1
    if not len(borders):
        return (np.arange(P) >= 16).astype(int)
    move = 7 if borders[0] < 13 else -7
    out = np.zeros(P, int)
    for b in borders:
        out[b + move:] = region[b]
    return out


def structure(name, region, seed):
    """(region of every position for the learner, separate circuits?)"""
    if name == 'one':
        return np.zeros(P, int), False
    if name == 'each':
        return np.arange(P), True
    if name == 'separate':
        return (region if region.any() else wrong_map(region, seed)), True
    return (region if name == 'told' else wrong_map(region, seed)), False


def circuit(a, region, W, y, rng):
    zone, separate = structure(a.structure, region, a.seed)
    m = ks.Zones(len(W), J, a.gates // 4, 4, rng, int(zone.max()) + 1)
    m.zone, m.R = zone.copy(), int(zone.max()) + 1
    if separate:
        for z in range(1, m.R):
            m.Z[0][z], m.Z[1][z], m.Z[2][z] = rng.integers(0, m.c.below), rng.integers(0, m.c.below), rng.integers(1, 15, m.c.K)
    live = learn(m, W, y, rng, a.steps, a.pick, price=a.price, separate=separate)
    return m, live


def code(m, live):
    """Nats to name the circuit as in one_rule.py: ln 16 for a table, ln(wires) for every wire that it reads, each version once"""
    c, total, seen = m.c, 0., set()
    for z in range(m.R):
        p = np.flatnonzero(m.zone == z)
        for g in np.flatnonzero(live[p][:, c.d:].any(0)):
            t, q = m.Z[2][z, g], ds.kind(m.Z[2][z, g])
            word = g, t, m.Z[0][z, g] if q & 1 else -1, m.Z[1][z, g] if q & 2 else -1
            if word not in seen:
                seen.add(word)
                total += np.log(16) + ((q & 1) + (q >> 1)) * np.log(c.below[g])
    return total


# ---------------------------------------------------------------- networks

def network(a, X, y, Xs, seed):
    """Learns on X (features, examples), returns counts for each of Xs"""
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    n, w = len(y), a.width
    t = [torch.tensor(np.ascontiguousarray(z), dtype=torch.float32) for z in (X, *Xs)]
    if a.structure == 'cnn':
        C = lambda i, s: [nn.Conv1d(i, w, 5, s, 2), nn.ReLU()]
        f = nn.Sequential(*C(t[0].shape[1], 2), *C(w, 2), *C(w, 2), nn.Flatten(), nn.Linear(w * 5, 10))
    elif a.structure == 'windows':
        class Add(nn.Module):
            def forward(self, z):
                return z.sum(2) / P ** .5
        f = nn.Sequential(nn.Conv1d(t[0].shape[1], w, 1), nn.ReLU(), nn.Conv1d(w, w, 1), nn.ReLU(), nn.Conv1d(w, 10, 1), Add())
    else:
        f = nn.Sequential(nn.Flatten(), nn.Linear(t[0][0].numel(), w), nn.ReLU(), nn.Linear(w, 10))
    o, target = torch.optim.AdamW(f.parameters(), 3e-3, weight_decay=a.decay), torch.tensor(y)
    size, total = min(100, n), a.net_steps
    done = 0
    while done < total:
        for i in torch.randperm(n).split(size):
            for g in o.param_groups:
                g['lr'] = 3e-3 * max(0., 1 - done / total)
            o.zero_grad()
            nn.functional.cross_entropy(f(t[0][i]), target[i]).backward()
            o.step()
            done += 1
    with torch.no_grad():
        return [f(z).numpy().T.astype(float) for z in t[1:]]


# ---------------------------------------------------------------- the code

def prepare(a):
    """Bits (inputs, examples, positions), labels, test bits, labels, region of the task, numbers for the CNN"""
    W, y, Wt, yt = ks.bits(8000, a.data)
    region, rules = ks.regions(a.task, a.seed)
    order = np.random.default_rng([a.data, a.order, 1]).permutation(8000)[:a.examples]
    W, Wt = (np.ascontiguousarray(ks.apply(w, region, rules)) for w in (W[:, order], Wt))
    return W, y[order], Wt, yt, region


def run(a):
    begin = time.perf_counter()
    W, y, Wt, yt, region = prepare(a)
    net = a.structure in ('net', 'cnn', 'windows')
    if a.structure == 'windows':
        B, Bt = W.transpose(1, 0, 2), Wt.transpose(1, 0, 2)
    elif net:  # the bits of every place once: (channels, places) from windows, at first bit of the window
        assert a.task == 'one'
        from input_bits import curves, encode
        x, _, xt, _ = curves(8000, a.data)
        order = np.random.default_rng([a.data, a.order, 1]).permutation(8000)[:a.examples]
        B, Bt = (np.concatenate([np.pad(g.astype(np.float32), ((0, 0), (0, 0), (0, 40 - g.shape[2]))) for g in groups]).transpose(1, 0, 2) for groups in encode(ks.ENCODING, x, (x, xt)))
        B = B[order]
    mix, lines, total, expected, start = Mixture(a.finer), [], 0., 0., 0
    for k, end in enumerate(ends(a.examples, a.first, a.factor)):
        begun = time.perf_counter()
        if not k:
            nats, test, error, here, facts = np.full(end, np.log(J)), np.log(J), 90., 90., ''
        else:
            rng = np.random.default_rng([a.seed, k, a.order])
            if net:
                Z, Zt = network(a, B[:start], y[:start], (B[start:end], Bt), a.seed * 1000 + k)
                facts = ''
            else:
                m, live = circuit(a, region, W[:, :start], y[:start], rng)
                unit = 1 / (m.c.votes * P) ** .5
                loss = softmax(m.run(W[:, :start]), y[:start], np.float32(1.4 * unit), np.zeros((J, start), np.float32))
                Z, Zt = m.run(W[:, start:end]) * unit, m.run(Wt) * unit
                facts = f' loss {loss:.0f} code {code(m, live):.0f} gates {int(live[:, m.c.d:].any(0).sum())}'
            test, error, here = mix.expect(Zt, yt, end - start), 100 * float((Zt.argmax(0) != yt).mean()), 100 * float((Z.argmax(0) != y[start:end]).mean())
            nats = mix.pay(Z, y[start:end])
        total += nats.sum()
        expected += test * (end - start)
        lines.append(f'{start}-{end}: {nats.sum():.1f} total {total:.1f} per {nats.mean():.3f} test {test:.3f} wrong {here:.1f} test {error:.1f} expected {expected:.1f}{facts} {time.perf_counter() - begun:.0f}s')
        start = end
    print(f'{a.task} {a.structure} data {a.data} order {a.order} seed {a.seed} ' + (f'width {a.width} decay {a.decay:g} steps {a.net_steps}' if net else f'price {a.price:g} steps {a.steps} gates {a.gates}') + ('' if a.finer == 1 else f' finer {a.finer}'), *lines, sep=' | ', flush=True)


def whole(a):
    """loss + code of one circuit learned on all curves, with the scale that suits the curves best"""
    W, y, Wt, yt, region = prepare(a)
    m, live = circuit(a, region, W, y, np.random.default_rng(a.seed))
    Z = m.run(W) / (m.c.votes * P) ** .5
    loss = -Mixture().table(Z, y).sum(1)
    c = code(m, live)
    print(f'{a.task} {a.structure} data {a.data} order {a.order} seed {a.seed} gates {a.gates} | whole {a.examples}: loss {loss.min():.0f} code {c:.0f} sum {loss.min() + c:.0f} guess {len(y) * np.log(J):.0f} test {100 * (m.run(Wt).argmax(0) != yt).mean():.1f}', flush=True)


def check():
    rng = np.random.default_rng(0)
    # the lengths are a code: over all possible labels of a block the probabilities add up to 1, also after other blocks
    Z, mix = rng.normal(size=(J, 3)) * 3, Mixture()
    mix.pay(rng.normal(size=(J, 20)), rng.integers(0, J, 20))
    w, s = mix.w.copy(), 0.
    for l in np.ndindex(J, J, J):
        mix.w = w.copy()
        s += np.exp(-mix.pay(Z, np.array(l)).sum())
    assert abs(s - 1) < 1e-9
    # a label does not change what was paid before it, and calibration costs at most ln 48 against the best scale
    Z, y = rng.normal(size=(J, 200)) * 2, rng.integers(0, J, 200)
    y[:120] = Z[:, :120].argmax(0)
    a1, y2 = Mixture().pay(Z, y), y.copy()
    y2[100] = (y2[100] + 1) % J
    a2 = Mixture().pay(Z, y2)
    assert np.allclose(a1[:100], a2[:100]) and not np.allclose(a1[100:], a2[100:])
    assert a1.sum() <= -Mixture().table(Z, y).sum(1).max() + np.log(48)
    # the length expected on other curves: a block that is the whole set costs what paying for it costs
    assert abs(Mixture().expect(Z, y, 200) - a1.mean()) < 1e-12 and abs(Mixture().expect(Z, y, 100) - (Mixture().pay(Z[:, :100], y[:100]).mean() + Mixture().pay(Z[:, 100:], y[100:]).mean()) / 2) < 1e-12
    # finer scales: a code as well, the old scales are among them, never much worse, and better where the best scale lies between two
    fine = Mixture(8)
    assert fine.scales.size == 178 and np.allclose(fine.scales[1::8], SCALES[1:]) and np.array_equal(Mixture(1).scales, SCALES)
    s = sum(np.exp(-Mixture(8).pay(Z[:, :2], np.array(l)).sum()) for l in np.ndindex(J, J))
    assert abs(s - 1) < 1e-9 and abs(fine.expect(Z, y, 200) - Mixture(8).pay(Z, y).mean()) < 1e-12
    U = rng.normal(size=(J, 20000)) * 6
    for scale, least, most in ((SCALES[12], -1e9, 3.), ((SCALES[12] * SCALES[13]) ** .5, 10., 1e9)):
        p = np.exp(scale * U) / np.exp(scale * U).sum(0)
        v = np.minimum((p.cumsum(0) < rng.random(20000)).sum(0), J - 1)
        gain = (Mixture().pay(U, v) - Mixture(8).pay(U, v)).sum()
        assert least < gain < most and gain > -np.log(178 / 24) - 1, (scale, gain)
    # the difference of two codes: a plain sum, and its standard error is the spread that new labels give
    u, v = rng.normal(size=(2, 2000, 400))
    each = [difference(u[k] + .1, v[k]) for k in range(2000)]
    assert abs(each[0][0] - sum(u[0] + .1 - v[0])) < 1e-9 and abs(np.std([d for d, _ in each]) / np.mean([e for _, e in each]) - 1) < .06
    assert ends(2000) == [20, 40, 80, 160, 320, 640, 1280, 2000] and ends(8000)[-3:] == [2000, 4000, 8000]
    X = rng.integers(0, 2, (608, 60, P)).astype(np.uint8)
    y = rng.integers(0, J, 60)
    a = argparse.Namespace(structure='one', seed=1, gates=64, steps=40, pick=4, price=0.)
    region, _ = ks.regions('three', 1)
    for name in ('one', 'told', 'separate', 'wrong', 'each'):
        a.structure = name
        m, live = circuit(a, region, X, y, np.random.default_rng(1))
        zone, separate = structure(name, region, 1)
        kept = m.count(m.S)
        assert (kept == m.run(X)).all() and (m.zone == zone).all() and all((m.A[p] == m.Z[0][zone[p]]).all() for p in range(P))
        first = softmax(ks.Zones(608, J, 16, 4, np.random.default_rng(1), m.R).run(X), y, np.float32(1.4 / (m.c.votes * P) ** .5), np.zeros((J, 60), np.float32))
        last = softmax(kept, y, np.float32(1.4 / (m.c.votes * P) ** .5), np.zeros((J, 60), np.float32))
        assert last < first, (name, first, last)
        assert code(m, live) > 0
    # the learner with one zone does what learn_zones does with one zone told, change for change
    for seed in (1, 2):
        one, two = (ks.Zones(608, J, 16, 4, np.random.default_rng(seed), 1) for _ in range(2))
        learn(one, X, y, np.random.default_rng(seed), 30, 4)
        ks.learn_zones(two, X, y, np.random.default_rng(seed), 30, 4, price=0., told=np.zeros(P, int), sharp0=1.4, sharp=1.4)
        assert all((u == v).all() for u, v in zip(one.Z, two.Z))
    for t in ('one', 'border', 'three', 'aba', 'detail'):
        for seed in range(1, 9):
            r, _ = ks.regions(t, seed)
            w = wrong_map(r, seed)
            assert len(np.unique(w)) == max(2, len(np.unique(r))) and (t == 'one' or (np.diff(w) != 0).sum() == (np.diff(r) != 0).sum())
    print('the lengths are a code, calibration looks only back, circuits equal a plain evaluation, one zone learns as learn_zones, wrong maps have as many borders')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'run', 'whole'])
    p.add_argument('--task', default='one', choices=['one', 'border', 'three', 'aba', 'detail'])
    p.add_argument('--structure', default='one', choices=['one', 'told', 'separate', 'wrong', 'each', 'net', 'cnn', 'windows'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--order', type=int, default=1)
    p.add_argument('--seed', type=int, default=1, help='of the circuit and of the borders')
    p.add_argument('--examples', type=int, default=2000)
    p.add_argument('--first', type=int, default=20)
    p.add_argument('--factor', type=float, default=2., help='growth of the blocks')
    p.add_argument('--finer', type=int, default=1, help='steps of the scales where one was')
    p.add_argument('--gates', type=int, default=1024)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--pick', type=int, default=8)
    p.add_argument('--price', type=float, default=0., help='of versions, while learning')
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--net-steps', type=int, default=1000)
    p.add_argument('--decay', type=float, default=.01)
    a = p.parse_args()
    {'check': check, 'run': lambda: run(a), 'whole': lambda: whole(a)}[a.mode]()
