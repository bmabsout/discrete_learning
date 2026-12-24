"""
The strongest opponent we could build for "start shared and let gates split off": start apart and merge.

The positions first learn on their own (price 0, a share --apart of the steps). Then they are merged and
the descent of discover_sharing.py goes on at the full price. Ways to merge (--how):

  none   nothing special, only the moves of discover_sharing.py (its price may rise, --rise)
  sweep  layer by layer: gates of different positions are matched by their behaviour on the same windows
         (up to inversion and swapped inputs) and renamed, which changes no output. Then every gate gets the
         best common pattern among the versions of all positions, and a position follows it if that is
         cheaper by the exact effects than its own version. --rounds sweeps while the price rises.
  pool   whole sub-circuits: the pattern is put together from the voting gates of all positions, each with
         all gates that feed it, chosen for the loss if every position uses the pattern
  best   control: everything is replaced by the best single circuit. This is really a shared start

Control --starts K: the parts come from K circuits that each learned shared by all positions, one after the other
in the same number of steps, instead of from positions that learned apart. --cycles C does this C times, each
time from copies of the last pooled circuit: a small population that learns, then recombines its best parts.

Work is counted in steps of --pick gates at all positions. A sweep costs one step per --pick gates. A pool
is charged a third of the number of gates in steps, more than its time was worth when measured (512 gates:
105 and 168 steps, charged 171; 2048 gates: 280 and 358, charged 682), best 50 (measured 12 and 26). The rest is left for the descent.

  python merge_sharing.py check
  python merge_sharing.py learn --how pool --apart .3 --price .3
"""
import argparse
import time

import numpy as np
from numba import get_num_threads, njit
from scipy.optimize import linear_sum_assignment

from discover_sharing import TABLES, Shared, learn, prepare, shared_part, swap
from scaling import forward, kind, liveness
from shared_scaling import effects, softmax

KIND = np.array([kind(t) for t in range(16)])
NOT_A = np.array([(t & 5) << 1 | (t & 10) >> 1 for t in range(16)])  # the table if the first input is inverted
NOT_B = np.array([(t & 3) << 2 | (t & 12) >> 2 for t in range(16)])
SWAP = np.array([swap(t) for t in range(16)])


def scale_at(m, f, sharp0=.03, sharp=1.):
    """How sharply votes count after the share f of the run, as in learn"""
    return np.float32(sharp0 * (sharp / sharp0) ** min(1., f / .8) / (m.c.votes * m.P) ** .5)


def alive(m):
    live = np.zeros((m.P, m.c.at[-1]), bool)
    for p in range(m.P):
        liveness(m.c.d, m.c.at, m.A[p], m.B[p], m.T[p], live[p])
    return live


def evaluate(m, row, X):
    """All signals of one row (position or pattern) on the inputs X (d, cases)"""
    c = m.c
    V, S = np.zeros((c.at[-1], X.shape[1]), np.uint8), np.zeros((c.J, X.shape[1]), np.int16)
    V[:c.d] = X
    forward(c.d, c.at, m.A[row], m.B[row], m.T[row], V, c.votes, S)
    return V, S


def rename(m, p, layer, order, turned):
    """At position p gate i of the layer becomes what gate order[i] was, inverted where turned[i]. No output changes"""
    c = m.c
    lo, hi = c.at[layer], c.at[layer + 1]
    k = np.arange(lo, hi) - c.d
    for W in (m.A, m.B, m.T, m.who):
        W[p, k] = W[p, k[order]]
    m.T[p, k[turned]] = 15 ^ m.T[p, k[turned]]
    where, flipped = np.arange(c.at[-1]), np.zeros(c.at[-1], bool)
    where[lo + order], flipped[lo + order] = np.arange(lo, hi), turned
    up = np.arange(hi - c.d, c.K)
    for W, table in ((m.A, NOT_A), (m.B, NOT_B)):
        f = flipped[W[p, up]]
        m.T[p, up[f]] = table[m.T[p, up[f]]]
        W[p, up] = where[W[p, up]]


def match(m, layer, live, sample, first=None):
    """
    Renames the gates of one layer at all positions so that the same name means the same behaviour, on the
    same windows for all. first: the position that names the gates, later rounds compare with the majority.
    Gates that follow a pattern, or feed one that does, keep their names. Returns the mean agreement
    """
    c, P = m.c, m.P
    lo, hi = c.at[layer], c.at[layer + 1]
    n, last = hi - lo, layer == len(c.at) - 2
    sig = np.array([2. * evaluate(m, p, sample)[0][lo:hi] - 1 for p in range(P)], np.float32)
    sig -= sig.mean(2, keepdims=True)
    sig /= np.linalg.norm(sig, axis=2, keepdims=True) + 1e-6
    use, stuck = live[:, lo:hi].astype(np.float32), m.who[:, lo - c.d:hi - c.d] >= 0
    for p in range(P):
        up = np.arange(hi - c.d, c.K)
        up = up[m.who[p, up] >= 0]
        for s in np.concatenate([m.A[p, up], m.B[p, up]]):
            if lo <= s < hi:
                stuck[p, s - lo] = True
    total, orders, turns = None, [np.arange(n)] * P, [np.zeros(n, bool)] * P
    for turn in range(3):
        ref = sig[first] * (.1 + use[first][:, None]) if turn == 0 and first is not None else total
        if ref is None:
            ref = (sig * use[:, :, None]).sum(0)
        ref = ref / (np.linalg.norm(ref, axis=1, keepdims=True) + 1e-6)
        total, score = np.zeros_like(sig[0]), []
        for p in range(P):
            R = ref @ sig[p].T
            G = (R if last else np.abs(R)) * (.01 + use[p])
            G[stuck[p]] = -9
            G[:, stuck[p]] = -9
            G[stuck[p], stuck[p]] = 0
            i = np.flatnonzero(stuck[p])
            G[i, i] = 99
            if last:  # a vote belongs to its class
                own = np.arange(n) // c.votes
                G[own[:, None] != own] = -999
            order = linear_sum_assignment(-G)[1]
            turned = np.zeros(n, bool) if last else (R[np.arange(n), order] < 0) & ~stuck[p]
            total += sig[p][order] * np.where(turned, -1, 1)[:, None] * use[p][order][:, None]
            orders[p], turns[p] = order, turned
            w = use[p][order] * (np.abs(sig[p][order]).sum(1) > 0)  # constant gates have no behaviour to compare
            score.append((np.abs(R[np.arange(n), order]) * w).sum() / max(1, w.sum()))
    for p in range(P):
        rename(m, p, layer, orders[p], turns[p])
        k = np.flatnonzero(m.A[p] > m.B[p])  # and the inputs in one order
        k = k[m.who[p, k] < 0]
        m.A[p, k], m.B[p, k], m.T[p, k] = m.B[p, k], m.A[p, k], SWAP[m.T[p, k]]
        live[p] = False
        liveness(c.d, c.at, m.A[p], m.B[p], m.T[p], live[p])
    return float(np.mean(score))


@njit(cache=True, fastmath=True)
def corners(V, a, b, q):
    """sum of q over the cases with inputs i + 2 j, for pairs of wires"""
    out = np.zeros((len(a), 4), np.float32)
    for s in range(len(a)):
        x, y = V[a[s]], V[b[s]]
        t0 = t1 = t2 = t3 = np.float32(0)
        for c in range(len(q)):
            u, w = np.float32(x[c]), np.float32(y[c])
            t0 += q[c]
            t1 += q[c] * u
            t2 += q[c] * w
            t3 += q[c] * u * w
        out[s, 0], out[s, 1], out[s, 2], out[s, 3] = t0 - t1 - t2 + t3, t1 - t3, t2 - t3, t3
    return out


def sweep_layer(m, X, y, rng, layer, price, scale, live, block=8):
    """Merges the gates of one layer, `block` names at a time, each accepted only if the objective falls. Returns names tried"""
    c, P, E = m.c, m.P, X.shape[1]
    d, at, prob = c.d, c.at, np.zeros((c.J, E), np.float32)
    D, moved, queue, shift = np.zeros((get_num_threads(), at[-1], E), np.uint8), np.zeros((get_num_threads(), at[-1]), np.uint8), np.zeros((get_num_threads(), at[-1]), np.int64), np.zeros((get_num_threads(), c.J, E), np.int16)
    q = np.zeros((c.K, E), np.float32)
    names = np.arange(at[layer], at[layer + 1]) - d
    names = rng.permutation(names[live[:, d + names].any(0)])
    m.run(X)
    for part in np.array_split(names, max(1, len(names) // block)):
        Z = m.rerun(live)
        before, plans = softmax(Z, y, scale, prob) + price * m.description(live), []
        gain = {g: [] for g in part}
        pairs = {g: np.unique(np.concatenate([np.stack([m.A[:P + 1, g], m.B[:P + 1, g]], 1)[np.append(live[:, d + g], True)]]), axis=0) for g in part}
        for p in range(P):
            todo = np.zeros(at[-1], bool)
            todo[d + part] = live[p, d + part]
            effects(d, at, m.A[p], m.B[p], m.T[p], m.V[p], live[p], todo, c.votes, 1, prob, y, scale, D, moved, queue, shift, q)
            for g in part:
                if live[p, d + g]:
                    F = corners(m.V[p], pairs[g][:, 0], pairs[g][:, 1], q[g]) @ TABLES
                    gain[g].append((p, F, float((q[g] * m.V[p][d + g]).sum())))
        for g in part:
            ps = np.array([p for p, _, _ in gain[g]])
            if not len(ps):
                continue
            F, now = np.array([f for _, f, _ in gain[g]]), np.array([o for _, _, o in gain[g]])
            keep = now - price * m.word[g]  # own version, or the old pattern as a deviation
            value = np.maximum(F, keep[:, None, None]).sum(0)
            w = np.unravel_index(value.argmax(), value.shape)
            plans.append((g, *pairs[g][w[0]], w[1], ps, F[:, w[0], w[1]] >= keep))
        while plans:
            old = m.A.copy(), m.B.copy(), m.T.copy(), m.who.copy()
            for g, a, b, t, ps, follow in plans:
                m.A[P, g], m.B[P, g], m.T[P, g] = a, b, t
                m.who[:, g] = 0  # where the gate is unused it follows too
                m.who[ps[~follow], g] = -1
                f = np.flatnonzero(m.who[:, g] == 0)
                m.A[f, g], m.B[f, g], m.T[f, g] = a, b, t
            Z = m.rerun(live)
            if softmax(Z, y, scale, prob) + price * m.description(live) <= before + 1e-3:
                break
            m.A[:], m.B[:], m.T[:], m.who[:] = old
            plans = plans[:len(plans) // 2]
    m.rerun(live)
    return len(names)


def sweep(m, X, y, rng, price, scale, matching=True):
    """Match and merge from the inputs up. Returns (names tried, agreement per layer)"""
    live, P = alive(m), m.P
    e, p = rng.integers(0, X.shape[1], 2000), rng.integers(0, P, 2000)
    sample, tried, agree = X[:, e, p], 0, []
    first = None
    if (m.who < 0).all():  # nothing is shared yet: the position that is best for all names the gates
        first = int(np.argmin(alone(m, X, y, scale)[0]))
    for layer in range(1, len(m.c.at) - 1):
        if matching:
            agree.append(match(m, layer, live, sample, first))
            if first is not None:
                k = np.arange(m.c.at[layer], m.c.at[layer + 1]) - m.c.d
                m.A[P, k], m.B[P, k], m.T[P, k] = m.A[first, k], m.B[first, k], m.T[first, k]
        tried += sweep_layer(m, X, y, rng, layer, price, scale, live)
    return tried, agree


def alone(m, X, y, scale):
    """Loss if all positions used the circuit of position z, for each z, and every vote summed over the positions"""
    c, P, E = m.c, m.P, X.shape[1]
    flat, prob = X.reshape(c.d, -1), np.zeros((c.J, E), np.float32)
    loss, votes = [], np.zeros((P, c.J * c.votes, E), np.int16)
    for z in range(P):
        for part in np.array_split(np.arange(E), max(1, E // 512)):  # small pieces stay in the cache
            V = evaluate(m, z, X[:, part].reshape(c.d, -1))[0][c.at[-2]:]
            votes[z][:, part] = 2 * V.reshape(len(V), len(part), P).sum(2, dtype=np.int16) - P
        loss.append(softmax(votes[z].reshape(c.J, c.votes, E).sum(1, dtype=np.int64), y, scale, prob))
    return loss, votes


@njit(cache=True, fastmath=True)
def tries(base, rest, right, cand, may, scale):
    """Loss for each candidate vote added to the counts `base` of one class; rest: log of the sum over the other classes"""
    out = np.full(len(cand), np.float32(np.inf), np.float32)
    for s in range(len(cand)):
        if may[s]:
            v, t = cand[s], np.float32(0)
            for e in range(len(base)):
                z = (base[e] + v[e]) * scale
                t += np.log1p(np.exp(z - rest[e])) - right[e] * (z - rest[e])
            out[s] = t
    return out


def cones(m, z):
    """For every voting gate of circuit z the gates below it that it depends on, as a matrix (votes, gates)"""
    c = m.c
    N = np.zeros((c.at[-1], c.K), bool)
    for k in range(c.K):
        N[c.d + k, k] = True
        if KIND[m.T[z, k]] & 1:
            N[c.d + k] |= N[m.A[z, k]]
        if KIND[m.T[z, k]] & 2:
            N[c.d + k] |= N[m.B[z, k]]
    return N[c.at[-2]:, :c.at[-2] - c.d]


def pool(m, X, y, rng, scale, rounds=2):
    """
    Puts the pattern together from voting gates of all positions with everything that feeds them, as far as
    the layers have room, and lets every position follow it. Returns (loss of the best single circuit, loss)
    """
    c, P, E = m.c, m.P, X.shape[1]
    loss, votes = alone(m, X, y, scale)
    best, V = int(np.argmin(loss)), c.votes
    N = np.array([cones(m, z) for z in range(P)])  # (positions, votes, gates below)
    layer = np.repeat(np.arange(len(c.at) - 2), np.diff(c.at)[1:])[:N.shape[2]]
    room = np.diff(c.at)[1:-1]
    onehot = np.eye(len(room), dtype=np.int32)[layer]
    chosen = np.array([[(best, j * V + i) for i in range(V)] for j in range(c.J)])  # (class, slot) -> circuit, vote
    count = np.zeros((P, N.shape[2]), np.int32)  # how many chosen votes need a gate
    for j in range(c.J):
        for z, k in chosen[j]:
            count[z] += N[z, k]
    Z = np.array([votes[chosen[j, :, 0], chosen[j, :, 1]].sum(0, dtype=np.int64) for j in range(c.J)]).astype(np.float32)
    now = loss[best]
    for _ in range(rounds):
        for slot in rng.permutation(c.J * V):
            j, i = divmod(int(slot), V)
            z, k = chosen[j, i]
            count[z] -= N[z, k]
            base = Z[j] - votes[z, k]
            H = np.delete(Z, j, 0) * scale
            top = H.max(0)
            rest = top + np.log(np.exp(H - top).sum(0))
            free = room - ((count > 0) @ onehot).sum(0)
            block = N[:, j * V:(j + 1) * V]
            need = (block & (count[:, None] == 0)).astype(np.float32) @ onehot.astype(np.float32)
            may = (need <= free).all(2).ravel()
            out = tries(base, rest.astype(np.float32), (y == j).astype(np.float32), votes[:, j * V:(j + 1) * V].reshape(-1, E), may, np.float32(scale))
            w = int(out.argmin())
            z, k = w // V, j * V + w % V
            chosen[j, i] = z, k
            count[z] += N[z, k]
            Z[j] = base + votes[z, k]
    now = softmax(np.round(Z).astype(np.int64), y, scale, np.zeros((c.J, E), np.float32))
    A, B, T = m.A.copy(), m.B.copy(), m.T.copy()
    name = np.tile(np.arange(c.at[-1]), (P, 1))  # new name of each gate that is taken over
    for l in range(len(room)):
        zs, ks = np.nonzero((count > 0) & (layer == l))
        name[zs, c.d + ks] = c.at[l + 1] + np.arange(len(zs))
        assert len(zs) <= room[l]
    def place(z, k, new):
        a, b = (name[z, W[z, k]] if KIND[T[z, k]] & bit else rng.integers(0, c.below[new]) for W, bit in ((A, 1), (B, 2)))
        m.A[P, new], m.B[P, new], m.T[P, new] = a, b, T[z, k]
    for z, k in zip(*np.nonzero(count > 0)):
        place(z, k, name[z, c.d + k] - c.d)
    for j in range(c.J):
        for i in range(V):
            z, k = chosen[j, i]
            place(z, c.at[-2] - c.d + k, c.at[-2] - c.d + j * V + i)
    m.who[:] = 0
    m.A[:P], m.B[:P], m.T[:P] = m.A[P], m.B[P], m.T[P]
    return loss[best], now, len(np.unique(chosen[:, :, 0]))


def merge(m, X, y, rng, steps, pick, price, how, apart, rounds=1, rise=0., matching=True, watch=None, note=print, inputs=None, starts=0, cycles=1):
    """The whole run. rise: share of the steps, after the time apart, in which the price grows to its full value"""
    first = int(round(apart * steps))
    if starts:
        charge, now = m.c.K // 3, 0
        part = int(round((first - (cycles - 1) * charge) / cycles))  # the last pooling is charged below
        assert part >= starts, 'no steps left to learn'
        for cycle in range(cycles):
            until = apart if cycle == cycles - 1 else (now + part) / steps
            for z in range(starts):
                one = Shared(m.c.d, m.c.J, m.width, m.depth, m.P, rng)
                one.free, one.may[:] = True, False
                if cycle:
                    one.A[m.P], one.B[m.P], one.T[m.P] = m.A[m.P], m.B[m.P], m.T[m.P]
                learn(one, X, y, rng, part // starts, pick, price=0., together=True, inputs=inputs, span=(now / steps, until))
                assert (one.who == 0).all()
                for W, V in ((m.A, one.A), (m.B, one.B), (m.T, one.T)):
                    W[z:m.P:starts] = V[m.P]
            m.who[:] = -1
            if cycle < cycles - 1:
                a = pool(m, X, y, rng, scale_at(m, until), 2)
                note(f'cycle {cycle + 1}: best circuit {a[0]:.0f}, put together {a[1]:.0f}')
                now += part + charge
    elif first:
        learn(m, X, y, rng, first, pick, price=0., release=0. if how != 'none' else None, watch=watch, inputs=inputs, span=(0., apart))
        if how != 'none':
            m.who[:] = -1  # what is equal by chance is not counted as shared
    f, spent, scale = apart, first, scale_at(m, apart)
    if how in ('pool', 'best'):
        a = pool(m, X, y, rng, scale, 0 if how == 'best' else 2)
        note(f'best circuit {a[0]:.0f}, put together {a[1]:.0f} from {a[2]} positions')
        spent += 50 if how == 'best' else m.c.K // 3
        learn(m, X, y, rng, steps - spent, pick, price=price, together=True, watch=watch, inputs=inputs, span=(spent / steps, 1.))
        return
    if how == 'none' and not rise:
        learn(m, X, y, rng, steps - spent, pick, price=price, watch=watch, inputs=inputs, span=(f, 1.))
        return
    parts = rounds if how == 'sweep' else 20
    for i in range(parts):
        now = price * (i + 1) / parts if rise else price
        if how == 'sweep':
            tried, agree = sweep(m, X, y, rng, now, scale_at(m, spent / steps), matching)
            spent += int(np.ceil(tried / pick))
            live = alive(m)
            note(f'sweep at price {now:.2f}: agreement of matched gates by layer {" ".join(f"{x:.2f}" for x in agree)}, shared {shared_part(m, live):.0f}%')
        until = int(steps * (apart + rise * (i + 1) / parts)) if i < parts - 1 else steps
        if until > spent:
            learn(m, X, y, rng, until - spent, pick, price=now, watch=watch, inputs=inputs, span=(spent / steps, until / steps))
            spent = until


def check():
    rng = np.random.default_rng(0)
    for t in range(16):
        for a in (0, 1):
            for b in (0, 1):
                assert NOT_A[t] >> (a + 2 * b) & 1 == t >> (1 - a + 2 * b) & 1 and NOT_B[t] >> (a + 2 * b) & 1 == t >> (a + 2 * (1 - b)) & 1
    X, y = rng.integers(0, 2, (10, 60, 5)).astype(np.uint8), rng.integers(0, 4, 60)

    def plain(m, row, X):  # separate evaluation, all signals
        V = list(X.astype(int))
        for a, b, t in zip(m.A[row], m.B[row], m.T[row]):
            V.append(t >> (V[a] + 2 * V[b]) & 1)
        return np.array(V)

    def follows(m):
        for p in range(m.P):
            f = m.who[p] == 0
            assert (m.A[p, f] == m.A[m.P, f]).all() and (m.B[p, f] == m.B[m.P, f]).all() and (m.T[p, f] == m.T[m.P, f]).all()
    for trial in range(20):
        m = Shared(10, 4, 20, 4, 5, rng)
        m.free = True
        if trial % 2:  # with some gates that already follow the pattern
            learn(m, X, y, rng, 40, 3, 30, price=.02)
        was, last, live = [plain(m, p, X[:, :, p]) for p in range(5)], m.c.at[-2], alive(m)
        size = m.description(live)
        for layer in range(1, 5):
            match(m, layer, live, X[:, rng.integers(0, 60, 80), rng.integers(0, 5, 80)], None if trial % 2 else 2)
            follows(m)
            for p in range(5):  # the votes of a class may change places, the counts of the classes may not change
                now = plain(m, p, X[:, :, p])[last:]
                assert (now.reshape(4, -1, 60).sum(1) == was[p][last:].reshape(4, -1, 60).sum(1)).all()
        assert abs(m.description(alive(m)) - size) < 1e-3
        # a hidden copy: the same circuit under other names must be found again
        z = Shared(10, 4, 20, 4, 5, rng)
        z.A[:], z.B[:], z.T[:] = z.A[0], z.B[0], z.T[0]
        for p in range(1, 5):
            for layer in range(1, 4):
                rename(z, p, layer, rng.permutation(20), rng.random(20) < .5)
        assert all((plain(z, p, X[:, :, 0])[z.c.at[-2]:] == plain(z, 0, X[:, :, 0])[z.c.at[-2]:]).all() for p in range(5))
        live = alive(z)
        sample = rng.integers(0, 2, (10, 1024)).astype(np.uint8)
        assert min(match(z, layer, live, sample, 0) for layer in range(1, 5)) > .999
        # the objective never rises in a sweep, and the stored signals are right
        scale, prob = scale_at(m, .5), np.zeros((4, 60), np.float32)
        value = lambda: softmax(m.run(X), y, scale, prob) + .1 * m.description(alive(m))
        before = value()
        sweep(m, X, y, rng, .1, scale)
        follows(m)
        assert value() <= before + .05
        # the pattern put together from sub-circuits has the loss that was promised for it
        m = Shared(10, 4, 20, 4, 5, rng)
        a = pool(m, X, y, rng, scale)
        follows(m)
        Z = sum((2 * plain(m, 5, X[:, :, p])[last:] - 1).reshape(4, -1, 60).sum(1) for p in range(5))
        H = Z * float(scale)
        real = float((np.log(np.exp(H).sum(0)) - H[y, np.arange(60)]).sum())
        assert abs(real - a[1]) < 1e-2 and a[1] <= a[0] + 1e-3, (real, a)
        assert (Z == m.run(X)).all()
    print('renaming keeps all counts and the description, hidden copies are found, sweeps never raise the objective, a pooled pattern has the promised loss')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--data', type=int, default=7, help='settings were chosen on 7')
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--window', type=int, default=16)
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--gates', type=int, default=512, help='per position')
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--pick', type=int, default=4)
    p.add_argument('--price', type=float, default=.3)
    p.add_argument('--how', choices=['none', 'sweep', 'pool', 'best'], default='pool')
    p.add_argument('--apart', type=float, default=.3, help='share of the steps in which the positions learn on their own')
    p.add_argument('--rise', type=float, default=0., help='share of the steps after that in which the price rises from 0')
    p.add_argument('--rounds', type=int, default=1, help='sweeps while the price rises')
    p.add_argument('--no-match', action='store_true', help='control: sweeps without renaming')
    p.add_argument('--starts', type=int, default=0, help='control: this many shared circuits instead of positions apart')
    p.add_argument('--cycles', type=int, default=1, help='with --starts: learn and pool this many times')
    p.add_argument('--encoding', help='other input bits, see input_bits.py')
    p.add_argument('--inputs', type=float, help='share of the candidate wires that come from the inputs')
    p.add_argument('--half-mirrored', action='store_true')
    p.add_argument('--shuffled', action='store_true')
    p.add_argument('--seeds', type=int, nargs='*', default=[1])
    a = p.parse_args()
    if a.mode == 'check':
        check()
    else:
        a.half_shuffled, a.flip = False, 0.
        W, y, Wt, yt = prepare(a)
        W, P = np.ascontiguousarray(W), W.shape[2]
        for seed in a.seeds:
            rng, start, track, notes = np.random.default_rng(seed), time.perf_counter(), [], []
            m = Shared(len(W), 10, a.gates // a.depth, a.depth, P, rng)
            m.width, m.depth = a.gates // a.depth, a.depth
            m.free = True  # the gates of the pattern are free, as with --free-pattern
            merge(m, W, y, rng, a.steps, a.pick, a.price, a.how, a.apart, a.rounds, a.rise, not a.no_match, note=notes.append, inputs=a.inputs, starts=a.starts, cycles=a.cycles)
            took, live = time.perf_counter() - start, alive(m)
            train, test = (100 * float((m.run(x).argmax(0) != z).mean()) for x, z in ((W, y), (Wt, yt)))
            loss = softmax(m.run(W), y, scale_at(m, 1.), np.zeros((10, len(y)), np.float32))
            print(f'{"half mirrored" if a.half_mirrored else "shuffled" if a.shuffled else "in order"}{f", {a.encoding}" if a.encoding else ""} | {a.how}, {f"{a.starts} shared starts{f' in {a.cycles} cycles' if a.cycles > 1 else str()}" if a.starts else "apart"} {a.apart:g}, rise {a.rise:g}, rounds {a.rounds} | seed {seed} | wrong: train {train:5.1f}% test {test:5.1f}% | shared {shared_part(m, live):.0f}% of gates | description {m.description(live):.0f} nats + loss {loss:.0f}, objective {a.price * m.description(live) + loss:.0f} | {"; ".join(notes)} | {took:.0f} s', flush=True)
