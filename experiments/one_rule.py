"""
One rule for all changes, of a gate or of structure: accept if  loss (nats, all training examples) + code length (nats)  goes down.

STATE. The positions are cut into runs, every run belongs to a zone. There is one circuit; a gate has one version for each
group of zones. A zone reads the inputs through a setting for each unit (one filter at one place of the window), one of
the 8 of relays.py `generic`: as is, left, right, mirrored in the window, and each of these turned. So a zone can be a translation
of another: the same gates, other settings.

CODE, price 1 for everything:
  zones     ln P for their number, ln P + ln C(P-1, B) for B borders, ln(R-1) for the zone of every run after the second
  settings  a zone: ln 8 for what most units have, ln 39 + ln C(38, n) + n ln 7 for n exceptions (among units that are read)
  gates     every version of a gate at work: ln 16 + ln(number of possible wires) for each wire that its table reads
  versions  ln(G+1) + ln C(G, s) for which s of G gates are split, ln(Bell(R) - 1) for how the zones of a split gate go together

GAIN. The examples lie in four blocks. Proposals are chosen on some blocks and judged by another one, which rotates:
(loss before - loss after on that block) * 4 against the growth of the code. No other constant.

TRIALS. New structure learns beside the circuit without it, both the same number of steps, both without one of the blocks.
At the end that block judges by the same criterion. 10 steps, twice as many after each failure, 10 again after a success.

  python one_rule.py check
  python one_rule.py learn --task aba --seed 1
"""
import argparse
import time
from math import comb, log

import numpy as np
from numba import get_num_threads, njit

import discover_sharing as ds
import known_structure as ks
from relays import MEMBERS, Relays
from shared_scaling import effects

P, UNITS, BLOCKS = ks.P, len(MEMBERS), 4
READS = np.array([[(t ^ t >> 1) & 5 > 0, (t ^ t >> 2) & 3 > 0] for t in range(16)])  # does a table read its first, second wire
BELL = [1, 1, 2, 5, 15, 52, 203]


@njit(cache=True, fastmath=True)
def losses(Z, y, scale, prob):
    """Class probabilities, returns the cross entropy of every example"""
    out = np.empty(len(y))
    for e in range(Z.shape[1]):
        top, total = Z[:, e].max(), 0.
        for j in range(len(Z)):
            prob[j, e] = np.exp(np.float32(Z[j, e] - top) * scale)
            total += prob[j, e]
        for j in range(len(Z)):
            prob[j, e] /= total
        out[e] = np.log(total) - (Z[y[e], e] - top) * scale
    return out


class Zoned(Relays):
    def __init__(self, d, J, width, depth, rng, most, first_free=False):
        self.first_free = first_free  # diagnosis: the first version of a gate costs nothing
        super().__init__(d, J, width, depth, rng, most, 'generic')
        self.unit = np.zeros((most, UNITS), int)
        self.lnb = np.log(self.c.below)

    def set_units(self, z, units, k):
        self.unit[z, units] = k
        self.put(z, self.group[units].ravel(), self.settings[units, k].ravel())

    def state(self):
        return [w.copy() for w in self.Z], self.zone.copy(), self.unit.copy()

    def back(self, state):
        (*self.Z,), self.zone, self.unit = [w.copy() for w in state[0]], state[1].copy(), state[2].copy()
        self.sync()

    def twin(self, rng):
        m = Zoned(self.d, self.J, self.c.at[-2] - self.c.at[-3], len(self.c.at) - 2, rng, self.most, self.first_free)
        m.back(self.state())
        m.X, m.V, m.S, m.was, m.set = self.X, self.V.copy(), self.S.copy(), self.was.copy(), self.set.copy()
        return m

    def price(self, g, t):
        return log(16) + self.lnb[g] * READS[t].sum(-1)

    def nats(self, live):
        """(zones, settings, gates) in nats"""
        used, first = np.unique(self.zone, return_index=True)
        R, runs = len(used), 1 + int((np.diff(self.zone) != 0).sum())
        zones = 2 * log(P) + log(comb(P - 1, runs - 1)) + max(0, runs - 2) * log(max(1, R - 1))
        settings = 0.
        for z, p in zip(used, first):
            read = live[p][self.group].any(1)
            n = int(read.sum() - np.bincount(self.unit[z, read], minlength=8).max())
            settings += log(8) + log(UNITS + 1) + log(comb(UNITS, n)) + n * log(7)
        use, K = live[first][:, self.d:], self.c.K
        w = [x[used, :K] for x in self.Z]
        paid, count = np.zeros(K), np.zeros(K, int)
        for i in range(R):
            new = use[i].copy()
            for j in range(i):
                new &= ~(use[j] & np.logical_and.reduce([x[i] == x[j] for x in w]))
            price = log(16) + self.lnb * READS[w[2][i]].sum(1)
            paid += np.where(new & ~(self.first_free & (count == 0)), price, 0)
            count += new
        G, s = int((count > 0).sum()), int((count > 1).sum())
        versions = log(G + 1) + log(comb(G, s)) + s * log(max(1, BELL[R] - 1)) if R > 1 else 0.
        return zones, settings, float(paid.sum() + versions)


class Learner:
    """The steps of one circuit. `held` is a block that takes no part, or None"""

    def __init__(self, m, y, rng, block, scale, pick=8, wires=128, inputs=.5):
        self.m, self.y, self.rng, self.block, self.scale, self.pick, self.wires, self.inputs = m, y, rng, block, scale, pick, wires, inputs
        E, n, c = len(y), get_num_threads(), m.c
        self.live, self.prob, self.n = np.zeros((P, c.at[-1]), bool), np.zeros((m.J, E), np.float32), 0
        self.space = np.zeros((n, c.at[-1], E), np.uint8), np.zeros((n, c.at[-1]), np.uint8), np.zeros((n, c.at[-1]), np.int64), np.zeros((n, m.J, E), np.int16)
        self.q = np.zeros((c.K, E), np.float32)
        self.moves, self.evidence = [], None

    def evaluate(self):
        self.loss, self.length = losses(self.m.rerun(self.live), self.y, self.scale, self.prob), sum(self.m.nats(self.live))

    def attempt(self, kind, change, judge):
        """Makes a change, keeps it if the block `judge` says that it pays"""
        m, old, loss, length = self.m, self.m.state(), self.loss, self.length
        change()
        m.sync()
        self.evaluate()
        gain = (loss - self.loss)[judge]
        grow = self.length - length
        ok = gain.sum() * len(self.y) / len(judge) - grow > -1e-3
        if ok and (gain.any() or abs(grow) > 1e-6):
            self.moves.append((kind, gain.sum() * len(self.y) / len(judge), gain.std() * len(self.y) / len(judge) ** .5, (loss - self.loss).sum(), grow, np.nan if self.held is None else (loss - self.loss)[self.block == self.held].sum() * BLOCKS))
        if not ok:
            m.back(old)
            self.loss, self.length = loss, length
        return ok

    def draw(self, below, size):
        gates = (self.rng.random(size) >= self.inputs) & (np.asarray(below) > self.m.d)
        return np.where(gates, self.rng.integers(self.m.d, np.maximum(below, self.m.d + 1), size), self.rng.integers(0, self.m.d, size))

    def step(self, held=None):
        m, c, rng, live, y, E = self.m, self.m.c, self.rng, self.live, self.y, len(self.y)
        d, K = c.d, c.K
        self.held = held
        free = [b for b in range(BLOCKS) if b != held]
        turn = free[self.n % len(free)]
        self.n += 1
        judge, choose = np.flatnonzero(self.block == turn), ~np.isin(self.block, [turn, -1 if held is None else held])
        up = np.float32(E / choose.sum())
        m.look(live)
        dead = np.flatnonzero(~live[:, d:].any(0))
        m.Z[0][:, dead], m.Z[1][:, dead], m.Z[2][:, dead] = self.draw(c.below[dead], len(dead)), self.draw(c.below[dead], len(dead)), rng.integers(1, 15, len(dead))
        m.sync()
        self.evaluate()
        gates = np.flatnonzero(live[:, d:].any(0))
        gates = rng.choice(gates, min(self.pick, len(gates)), replace=False)
        e = np.zeros((P, len(gates), E), np.float32)
        for p in range(P):
            todo = np.zeros(c.at[-1], bool)
            todo[d + gates] = live[p, d + gates]
            effects(d, c.at, m.A[p], m.B[p], m.T[p], m.V[p], live[p], todo, c.votes, 1, self.prob, y, self.scale, *self.space, self.q)
            e[p] = self.q[gates] * (choose * up)
            e[p, ~todo[d + gates]] = 0
        if self.evidence is not None:
            self.evidence.see(m, e)
        plans = [self.plan(g, e[:, i]) for i, g in enumerate(gates)]

        def put(some):
            for g, side, versions in some:
                for group, o, wire, table in versions:
                    m.Z[side][group, g], m.Z[1 - side][group, g], m.Z[2][group, g] = wire, o, table if side == 0 else ds.swap(table)
        if plans and not self.attempt('gates', lambda: put(plans), judge) and len(plans) > 1:
            for one in plans:
                self.attempt('gate', lambda: put([one]), judge)
        if len(np.unique(m.zone)) > 1:
            self.border(judge)
            self.setting(choose * up, judge)

    def plan(self, g, e):
        """The best way to divide the zones into groups with a version each, for one wire of gate g"""
        m, rng, d = self.m, self.rng, self.m.d
        side = rng.integers(2)
        W, O = (m.Z[0], m.Z[1]) if side == 0 else (m.Z[1], m.Z[0])
        work = np.flatnonzero(self.live[:, d + g])
        zones = [int(z) for z in np.unique(m.zone[work])]
        others, cand = np.unique(O[zones, g]), np.concatenate([W[zones, g], self.draw(m.c.below[g], self.wires)])
        F = {z: np.zeros((len(others), len(cand), 4), np.float32) for z in zones}
        for p in work:
            for k, o in enumerate(others):
                F[m.zone[p]][k] += ds.quadrants(m.V[p], cand, m.V[p][o], e[p])
        price, best, groups = m.price(g, np.arange(16)), (-np.inf, None), {}
        for part in ks.partitions(zones):
            value = 0.
            for i, group in enumerate(part):
                group = tuple(sorted(group))
                pay = not (m.first_free and i == 0)
                if (group, pay) not in groups:
                    U = sum(F[z] for z in group) @ ds.TABLES - price * pay
                    w = np.unravel_index(U.argmax(), U.shape)
                    groups[group, pay] = float(U[w]), list(group), others[w[0]], cand[w[1]], w[2]
                value += groups[group, pay][0]
            if value > best[0]:
                best = value, [groups[tuple(sorted(group)), not (m.first_free and i == 0)][1:] for i, group in enumerate(part)]
        return g, side, best[1]

    def border(self, judge):
        """The position on one side of a border goes to the zone on the other side"""
        m = self.m
        b = self.rng.choice(np.flatnonzero(np.diff(m.zone)))
        p, q = (b, b + 1) if self.rng.random() < .5 else (b + 1, b)

        def change():
            m.zone[p] = m.zone[q]
        self.attempt('border', change, judge)

    def setting(self, weight, judge):
        """A unit of a zone gets the setting that is best to first order"""
        m, d = self.m, self.m.d
        z = self.rng.choice(np.unique(m.zone))
        at = np.flatnonzero(m.zone == z)
        u = self.rng.choice(np.flatnonzero(self.live[at[0]][m.group].any(1)))
        relays, n, E = m.group[u], self.m.c.at[-1], len(self.y)
        G = np.zeros(8)
        first, none = np.concatenate([[0], m.c.at]), np.zeros(d, np.int64)
        if not hasattr(self, 'q2'):
            self.q2 = np.zeros((n, E), np.float32)
        for p in at:  # the relays are the first layer of a circuit without inputs, so that `effects` can flip them
            todo, gates = np.zeros(n, bool), self.live[p].copy()
            todo[relays], gates[:d] = self.live[p, relays], False
            effects(0, first, *(np.concatenate([none, w[p]]) for w in (m.A, m.B, m.T)), m.V[p], gates, todo, m.c.votes, 1, self.prob, self.y, self.scale, *self.space, self.q2)
            for i, r in enumerate(relays):
                if todo[r]:
                    x = self.q2[r] * weight
                    for k in range(8):
                        s = m.settings[u, k, i]
                        G[k] += x @ (m.X[s // 2, :, p] ^ np.uint8(s % 2))
        G[m.unit[z, u]] = -np.inf
        k = int(G.argmax())
        self.attempt('setting', lambda: m.set_units(z, np.array([u]), k), judge)


class Evidence:
    """
    Which run of positions would agree better with the others if it read the inputs through other settings? How the
    use of a shared gate goes together with every input is a vector at each position. S[k][q, p] adds up the products of
    the vector of q read through settings k with that of p as it reads now; k: the 8 settings, then the zones there are.
    Neighbouring inputs are alike, which makes different settings look alike, so the products are taken with the inverse
    of the covariance of the inputs (plus a hundredth of its largest eigenvalue). All this only proposes.
    """

    def __init__(self, X):
        self.F = np.ascontiguousarray(X.transpose(2, 0, 1), np.float32)
        self.F -= self.F.mean(2, keepdims=True)
        value, vector = np.linalg.eigh(sum(f @ f.T for f in self.F))
        self.M = (vector / (np.maximum(value, 0) + .01 * value[-1])) @ vector.T
        self.clear()

    def clear(self):
        self.S, self.now = None, None

    def see(self, m, e):
        H = np.stack([e[p] @ self.F[p].T for p in range(P)])  # (positions, gates, inputs)
        read = lambda h, codes: h[..., codes // 2] * (1 - 2 * (codes % 2))
        inputs = np.empty((8 + m.most, m.d), int)
        for k in range(8):
            inputs[k, m.group.ravel()] = m.settings[:, k].ravel()
        inputs[8:] = m.codes()
        here = np.stack([read(H[p], inputs[8 + m.zone[p]]) for p in range(P)])
        plain, here = here.reshape(P, -1), (here @ self.M).reshape(P, -1)
        S = np.stack([read(H, i).reshape(P, -1) @ here.T for i in inputs])
        now = plain @ here.T
        size = max(np.trace(now), 1e-9)
        self.S = S / size + (0 if self.S is None else self.S)
        self.now = now / size + (0 if self.now is None else self.now)

    def birth(self, m, not_again):
        """not_again: what failed since the last success. The best (score, first, end, settings): settings 0-7 for a new zone, 8 + z to join zone z, -1 for a copy. Or (zone, None, setting)"""
        best, zones = (0., None), np.unique(m.zone)
        for z in zones if len(zones) > 1 else []:  # a whole zone reads through other settings
            i, j = m.zone == z, m.zone != z
            for k in range(8):
                score = (self.S[k] - self.now)[i][:, j].sum()
                if score > best[0] and (m.unit[z] != k).any() and (z, None, k) not in not_again:
                    best = score, (int(z), None, k)
        for i in range(P):
            for j in range(i + 1, P + 1):
                z = m.zone[i]
                if (m.zone[i:j] != z).any():
                    break
                rest = m.zone == z
                rest[i:j] = False
                if not rest.any():
                    continue
                cross = self.now[i:j][:, rest].sum()
                ways = [(-cross, -1)] + [(self.S[k][i:j][:, rest].sum() - cross, k) for k in range(8)]
                ways += [(self.S[8 + o][i:j][:, m.zone == o].sum() - cross, 8 + int(o)) for o in zones if o != z]
                if len(zones) == m.most:
                    ways = [w for w in ways if w[1] >= 8]
                for score, k in ways:
                    if score > best[0] and not any(b and c == k and 2 * max(0, min(j, b) - max(i, a)) > max(j, b) - min(i, a) for a, b, c in (x for x in not_again if len(x) == 3)):
                        best = score, (i, j, k)
        return best


def learn(m, X, y, rng, steps, scale, pick=8, watch=None):
    """steps: all steps, those of trials included. Returns the learner and the history"""
    E = len(y)
    block = rng.permutation(np.arange(E) % BLOCKS)
    m.run(X)
    main = Learner(m, y, rng, block, scale, pick)
    main.evidence = Evidence(X)
    length, turn, failed, log_, spent, trials, moves, seen = 10, 0, [], [], 0, 0, [], 0
    while spent < steps:
        if main.evidence.S is None:  # at the start and after a success: collect evidence for as long as the next trial
            main.step()
            spent, seen = spent + 1, 1
            continue
        if seen < length:
            main.step()
            spent, seen = spent + 1, seen + 1
            continue
        zones = np.unique(m.zone)
        n = min(length, (steps - spent) // 2)
        what = None
        if n == length:
            if turn % 2 and any((a, b) not in failed for a in zones for b in zones if a != b):
                what = 'death'
            else:
                score, way = main.evidence.birth(m, failed)
                what = 'birth' if way else None
        turn += 1
        if what is None:
            main.step()
            spent += 1
            continue
        held = trials % BLOCKS
        trials += 1
        other = m.twin(rng)
        if what == 'birth':
            i, j, k = way
            failed.append(way)
            old = m.zone[i]
            if j is None:
                other.set_units(i, np.arange(UNITS), k)
            elif k >= 8:
                other.zone[i:j] = k - 8
            else:
                z = next(z for z in range(m.most) if z not in zones)
                for w in other.Z:
                    w[z] = w[old]
                other.unit[z] = other.unit[old]
                if k >= 0:
                    other.set_units(z, np.arange(UNITS), k)
                other.zone[i:j] = z
            name = f'zone of {np.flatnonzero(m.zone == i)[0]} setting {k}' if j is None else f'{"join" if k >= 8 else "new"} {i}-{j - 1} setting {k}'
        else:  # the pair of zones that costs least now, seen by all blocks but the one that judges
            main.evaluate()
            start, found = m.state(), []
            for a in zones:
                for b in zones:
                    if a != b and (a, b) not in failed:
                        m.zone[m.zone == a] = b
                        m.sync()
                        keep = main.loss, main.length
                        main.evaluate()
                        found.append((main.loss[block != held].sum() * BLOCKS / (BLOCKS - 1) + main.length, a, b))
                        main.loss, main.length = keep
                        m.back(start)
            _, a, b = min(found)
            failed.append((a, b))
            main.evaluate()
            other.zone[other.zone == a] = b
            name = f'zone {a} into {b}'
        other.sync()
        side = Learner(other, y, rng, block, scale, pick)
        main.evidence.clear()
        for _ in range(length):
            main.step(held)
            side.step(held)
        spent, seen = spent + 2 * length, 2 * length
        main.evaluate()
        side.evaluate()
        gain, grow = (main.loss - side.loss)[block == held], side.length - main.length
        est, err = gain.sum() * BLOCKS, gain.std() * E / len(gain) ** .5
        same = (other.zone[:, None] == other.zone) == (m.zone[:, None] == m.zone)
        gone = same.all() and (other.unit[other.zone] == m.unit[m.zone]).all()  # the new structure did not last: nothing to accept
        ok = est > grow and not gone
        log_.append(f'{spent} {what} {name}: {length} steps, gain {est:.0f}+-{err:.0f} (all examples {(main.loss - side.loss).sum():.0f}), code {grow:+.0f} {"YES" if ok else "gone" if gone else "no"}')
        if ok:
            m.back(other.state())
            main.evaluate()
            moves += side.moves
            length, failed, turn = 10, [], 0
            main.evidence.clear()
        else:
            length *= 2
        if watch:
            watch(log_[-1], m)
    main.evaluate()
    main.moves += moves
    return main, log_


def run(a):
    W, y, Wt, yt = ks.bits(a.examples, a.data)
    region, rules = ks.regions(a.task, a.seed)
    W, Wt = np.ascontiguousarray(ks.apply(W, region, rules)), np.ascontiguousarray(ks.apply(Wt, region, rules))
    rng, start = np.random.default_rng(a.seed), time.perf_counter()
    m = Zoned(len(W), 10, a.gates // 4, 4, rng, 6, a.first_free)
    scale = np.float32(1.4 / (m.c.votes * P) ** .5)
    t, history = learn(m, W, y, rng, a.steps, scale, a.pick)
    seconds = time.perf_counter() - start
    train, test = (100 * float((m.run(x).argmax(0) != z).mean()) for x, z in ((W, y), (Wt, yt)))
    m.run(W)
    t.evaluate()
    zones, settings, gates = m.nats(t.live)
    v = ks.versions(m, t.live)
    count = np.array([len(np.unique(x[x >= 0])) for x in v.T])
    names = ks.by_first(m.zone)
    used = {names[p]: m.zone[p] for p in range(P)}
    print(f'{a.task} one_rule{" first free" if a.first_free else ""} data {a.data} seed {a.seed} | wrong: train {train:.1f}% test {test:.1f}% | loss {t.loss.sum():.0f} | code {gates + zones + settings:.0f}: gates {gates:.0f} zones {zones:.0f} settings {settings:.0f}'
          f' | gates {(count > 0).sum()}, split {(count > 1).sum()} | zones {len(used)} agree {ks.rand_index(m.zone, region):.2f} | {seconds:.0f} s')
    print('true  ' + ks.by_first(region) + ' ' + ' '.join(rules))
    print('zones ' + names)
    for n, z in used.items():
        read = t.live[np.flatnonzero(m.zone == z)[0]][m.group].any(1)
        print(f'settings {n}: units read with setting 0-7: {np.bincount(m.unit[z, read], minlength=8).tolist()}')
    for kind in sorted({x[0] for x in t.moves}):
        x = np.array([x[1:] for x in t.moves if x[0] == kind])
        print(f'accepted {kind}: {len(x)}, gain estimated {x[:, 0].sum():.0f}, on all examples {x[:, 2].sum():.0f}, standard error of the sum {(x[:, 1] ** 2).sum() ** .5:.0f}, code {x[:, 3].sum():+.0f}'
              + (lambda w: f' | {len(w)} of them in trials: estimated {w[:, 0].sum():.0f}, on the block that took no part {w[:, 4].sum():.0f}')(x[~np.isnan(x[:, 4])]))
    for h in history:
        print('trial ' + h)


# ---------------------------------------------------------------- check

def plain(m, y, scale):
    """Loss of every example and nats, computed anew by simple means from Z, zone, unit and X"""
    c, d, K = m.c, m.d, m.c.K
    votes, work, read = np.zeros((10, len(y))), {}, {}
    for p in range(P):
        z = m.zone[p]
        A, B, T = (w[z, :K] for w in m.Z)
        V = [None] * d
        for u in range(UNITS):
            for i, r in enumerate(MEMBERS[u]):
                s = m.settings[u, m.unit[z, u], i]
                V[r] = m.X[s // 2, :, p].astype(int) ^ (s % 2)
        for a, b, t in zip(A, B, T):
            V.append(t >> (V[a] + 2 * V[b]) & 1)
        for i, k in enumerate(range(c.at[-2], c.at[-1])):
            votes[i // c.votes] += 2 * V[k] - 1
        if z not in work:
            on = np.zeros(c.at[-1], bool)
            on[c.at[-2]:] = True
            wires = {}
            for g in range(K - 1, -1, -1):
                if on[d + g]:
                    t = [int(T[g]) >> i & 1 for i in range(4)]
                    r = (t[0] != t[1] or t[2] != t[3]), (t[0] != t[2] or t[1] != t[3])
                    on[A[g]] |= r[0]
                    on[B[g]] |= r[1]
                    wires[g] = (A[g], B[g], T[g]), sum(r)
            work[z], read[z] = wires, [int(m.unit[z, u]) for u in range(UNITS) if on[MEMBERS[u]].any()]
    v = votes * float(scale)
    loss = np.log(np.exp(v - v.max(0)).sum(0)) + v.max(0) - v[y, np.arange(len(y))]
    order = list(m.zone)
    runs, R = 1 + sum(a != b for a, b in zip(order, order[1:])), len(set(order))
    nats = 2 * np.log(P) + np.log(comb(P - 1, runs - 1)) + sum(np.log(R - 1) for _ in range(runs - 2))
    for s in read.values():
        n = len(s) - max(s.count(k) for k in range(8))
        nats += np.log(8) + np.log(39) + np.log(comb(38, n)) + n * np.log(7)
    G, split = 0, 0
    for g in range(K):
        kinds = {}
        for z in sorted(work):
            if g in work[z]:
                kinds.setdefault(work[z][g][0], work[z][g][1])
        price = [np.log(16) + r * np.log(c.below[g]) for r in kinds.values()]
        nats += sum(price[1:] if m.first_free else price)
        G, split = G + (len(kinds) > 0), split + (len(kinds) > 1)
    if R > 1:
        nats += np.log(G + 1) + np.log(comb(G, split)) + split * np.log(max(1, len(list(ks.partitions(list(range(R))))) - 1))
    return loss, nats


def check():
    W, y, _, _ = ks.bits(400, 7)
    region, rules = ks.regions('three', 1)
    W = np.ascontiguousarray(ks.apply(W, region, rules))
    evaluate = Learner.evaluate
    for free in (False, True):
        rng = np.random.default_rng(1)
        m = Zoned(len(W), 10, 40, 4, rng, 6, free)
        scale = np.float32(1.4 / (m.c.votes * P) ** .5)
        seen, worst, attempt, now = {}, [0., 0.], Learner.attempt, ['other']

        def compare(self):
            evaluate(self)
            loss, nats = plain(self.m, y, scale)
            a, b = abs(loss - self.loss).max(), abs(nats - self.length)
            assert a < 1e-4 and b < 1e-6 * nats, (now[0], a, nats, self.length)
            worst[:] = max(worst[0], a), max(worst[1], b)
            seen[now[0]] = seen.get(now[0], 0) + 1

        def named(self, kind, change, judge):
            now[0] = kind
            out = attempt(self, kind, change, judge)
            now[0] = 'other'
            before = self.loss.copy(), self.length
            compare(self)  # after a refusal the state is really the old one
            assert abs(before[0] - self.loss).max() < 1e-6 and before[1] == self.length
            return out
        Learner.evaluate, Learner.attempt = compare, named
        try:
            # a zone by hand first, with gates of its own, so that all moves occur
            m.zone[12:] = 1
            m.set_units(1, np.arange(UNITS), 4)
            m.Z[2][1, :m.c.K:7] = 6
            m.sync()
            t, history = learn(m, W, y, rng, 110, scale, 4)
        finally:
            Learner.evaluate, Learner.attempt = evaluate, attempt
        print(f'first version {"free" if free else "paid"}: loss of every example and code equal a plain evaluation:', ', '.join(f'{k} {n}' for k, n in sorted(seen.items())), f'(largest difference {worst[0]:.0e}, {worst[1]:.0e} nats)')
        print('   ' + '; '.join(history))
        assert {'gates', 'gate', 'border', 'setting'} <= set(seen) and history
    # a circuit read through the settings of a rule votes as on the plain curves: the truth is in the language, and cheap
    X = ks.bits(200, 7)[0]
    m = Zoned(len(X), 10, 40, 4, np.random.default_rng(2), 6)
    votes = m.run(X)
    live = np.zeros((P, m.c.at[-1]), bool)
    m.look(live)
    nats = sum(m.nats(live))
    for r, k in ((1, 4), (2, 3)):
        m.set_units(r, np.arange(UNITS), k)
    m.zone = region.copy()
    m.sync()
    assert (m.run(np.ascontiguousarray(ks.apply(X, region, rules))) == votes).all()
    for w in m.Z:
        w[1:, :m.c.K] = w[0, :m.c.K]
    m.sync()
    m.look(live)
    print(f'three regions as translations: the same votes, {sum(m.nats(live)) - nats:.1f} nats more')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--task', default='border', choices=['one', 'border', 'three', 'aba', 'detail'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--examples', type=int, default=2000)
    p.add_argument('--gates', type=int, default=256)
    p.add_argument('--steps', type=int, default=1500, help='all steps, those of trials included')
    p.add_argument('--pick', type=int, default=8)
    p.add_argument('--first-free', action='store_true', help='diagnosis: the first version of a gate costs nothing')
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    check() if a.mode == 'check' else run(a)
