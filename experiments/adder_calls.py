"""Proposals of whole calls inside compose.learn, on RdsT's adder task (digits, 75 shown pairs). python adder_calls.py --split 7b --way plain|help|given --starts 0 1 .. """
import argparse, itertools, pickle, time
import numpy as np
from numba import njit
import compose as C
import arguments


@njit(cache=True)
def every_call(V, mask, F, k, Y, keep):
    """All assignments of 2 * signals (even: as it is, odd: inverted; 0 is the constant) to k ports. Those whose outputs equal most of the answers Y, up to inversion"""
    n, W, m = 2 * len(V), V.shape[1], len(F)
    Z = np.zeros((n, W), np.uint64)
    for i in range(n):
        for w in range(W):
            Z[i, w] = (V[i >> 1, w] ^ (mask[w] if i & 1 else np.uint64(0)))
    part = np.zeros((k + 1, 1 << k, W), np.uint64)
    part[0, 0] = mask
    r, out, found, top, count = np.zeros(k, np.int64), np.zeros((m, W), np.uint64), np.zeros((keep, k), np.int64), 1, 0
    p, r[0] = 0, -1
    while p >= 0:
        r[p] += 1
        if r[p] == n:
            p -= 1
            continue
        for a in range(1 << p):  # cases of every pattern of the ports so far
            for w in range(W):
                part[p + 1, a | 1 << p, w] = part[p, a, w] & Z[r[p], w]
                part[p + 1, a, w] = part[p, a, w] & ~Z[r[p], w]
        if p < k - 1:
            p += 1
            r[p] = -1
            continue
        hits = 0
        for o in range(m):
            out[o] = 0
            for a in range(1 << k):
                if F[o, a]:
                    for w in range(W):
                        out[o, w] |= part[k, a, w]
        for t in range(len(Y)):
            hit = False
            for o in range(m):
                same = other = True
                for w in range(W):
                    same &= out[o, w] == Y[t, w]
                    other &= out[o, w] == Y[t, w] ^ mask[w]
                hit |= same or other
            hits += hit
        if hits > top:
            top, count = hits, 0
        if hits == top and count < keep:
            found[count] = r
            count += 1
    return top, found[:count]


def shown_pairs(data, left_out, both=False):
    rng = np.random.default_rng([data, 31])
    while True:
        shown = np.ones((10, 10), bool)
        if both:
            for u, v in rng.permutation(np.argwhere(np.triu(shown))):
                if (~shown).sum() + 1 + (u != v) <= left_out:
                    shown[u, v] = shown[v, u] = False
        else:
            shown.ravel()[rng.choice(100, left_out, replace=False)] = False
        if min(shown.sum(0).min(), shown.sum(1).min()) >= 5:
            return shown


def cases(pairs, each):
    u, v = np.repeat(pairs, each, 0).T
    return np.array([(w >> k) & 1 for w in (u, v) for k in range(4)]), np.array([((u + v) >> k) & 1 for k in range(5)])


def is_adder(bodies, b):
    """Two outputs of body b are sum and carry of three of its ports, up to inversions (the other ports held at 0 or 1)"""
    n = bodies[b][0]
    if n < 3 or n > 8 or len(bodies[b][2]) < 2:
        return False
    z = C.bits_of(np.arange(1 << n), n)
    F = [np.asarray(v) for v in C.run_plain(bodies, b, list(z))]
    import itertools
    for p in itertools.combinations(range(n), 3):
        rest = [q for q in range(n) if q not in p]
        for held in range(1 << len(rest)):
            at = [i for i in range(1 << n) if all((i >> q & 1) == (held >> j & 1) for j, q in enumerate(rest))]
            T = [f[at] for f in F]
            for flips in range(8):
                x = [z[q][at] ^ (flips >> j & 1) for j, q in enumerate(p)]
                s, c = (sum(x) & 1), (sum(x) >> 1)
                has = lambda w: any((t == w).all() or (t != w).all() for t in T)
                if has(s) and has(c):
                    return True
    return False


class Proposals:
    """For a definition of the present program: a main made of its calls, sought from the wanted answers"""

    def __init__(self, X, Y):
        _, at = np.unique(X, axis=1, return_index=True)
        self.X, self.Y, self.known, self.a = X[:, at], Y[:, at], {}, argparse.Namespace(hard=2.5, beam=300)
        self.spent, self.built, self.beam = 0., 0, 30

    def explore(self, b, nodes=60, seconds=1.):
        """Depth first over the calls that deliver most open answers exactly, one per different set of the other outputs"""
        end, best = time.time() + seconds, None
        stack = [([], [x.astype(np.uint8) for x in self.X], [(1, i, 0) for i in range(len(self.X))], [None] * len(self.Y))]
        while stack and nodes and time.time() < end:
            items, S, names, outs = stack.pop()
            nodes -= 1
            done = sum(o is not None for o in outs)
            if items and (best is None or (done, -len(items)) > best[0]):
                best = (done, -len(items)), (items, outs)
            if done == len(outs):
                break
            if len(items) >= 12:
                continue
            for refs, out in reversed(self.next(b, np.array(S), outs)):
                O = list(outs)
                for o, v in enumerate(out):
                    for t, y in enumerate(self.Y):
                        if O[t] is None and ((v == y).all() or (v != y).all()):
                            O[t] = (2, len(items), o, int(v[0] != y[0]))
                args = [(0, 0, 0, int(r) & 1) if r < 2 else (*names[(int(r) >> 1) - 1], int(r) & 1) for r in refs]
                stack.append((items + [[None, args]], S + list(out), names + [(2, len(items), o) for o in range(b.m)], O))
        return best and best[1]

    def next(self, b, S, outs, most=8):
        """[(references, outputs)] of the calls that deliver most"""
        E, found = S.shape[1], {}
        pack = lambda A: C.pack(np.asarray(A, np.uint8).reshape(-1, E))
        top, calls = every_call(pack(np.concatenate([np.zeros((1, E), np.uint8), S])), pack(np.ones((1, E)))[0], b.F, b.k, pack(self.Y[[t for t, o in enumerate(outs) if o is None]]), 5000)
        for refs in calls:
            out = b(arguments.values(S, refs)).astype(np.uint8)
            key = b''.join((v ^ v[0]).tobytes() for v in out)
            size = sum(r > 1 and r & 1 for r in refs), sum(r > 1 for r in refs)  # few inversions, few signals
            if key not in found or size < found[key][2]:
                found[key] = refs, out, size
        found = {k: v[:2] for k, v in found.items()}
        simple = lambda z: (sum(int(r) & 1 for r in z[0]), sum(int(r) > 1 for r in z[0]))
        return sorted(found.values(), key=simple)[:most]

    def main_of(self, bodies, e):
        """Calls and answers (None: not delivered), or None if nothing is delivered. Kept per function"""
        b = arguments.block_of(bodies, e)
        key = b.F.tobytes(), b.F.shape
        if key not in self.known:
            t = time.time()
            self.known[key] = self.explore(b)
            self.spent, self.built = self.spent + time.time() - t, self.built + 1
        return self.known[key]

    def program(self, bodies, e):
        """The present program with that main. Answers that were not delivered keep the present way"""
        got = self.main_of(bodies, e)
        if not got:
            return None
        items, outs = got
        n, old, was = bodies[-1]
        keep = any(o is None for o in outs)
        first = len(old) if keep else 0
        move = lambda r: (r[0], r[1] + first, *r[2:]) if r[0] == 2 else tuple(r)
        new = [[16 + e, [move(r) for r in args]] for _, args in items]
        r = bodies[:-1] + [[n, (list(old) if keep else []) + new, [was[t] if o is None else move(o) for t, o in enumerate(outs)]]]
        return r if C.fits(r) else None


def canonical(F):
    """The same for blocks that differ in order or inversion of ports and outputs"""
    k = int(np.log2(F.shape[1]))
    at, best = np.arange(1 << k), None
    for p in itertools.permutations(range(k)) if k <= 5 else [range(k)]:
        q = sum((at >> j & 1) << i for j, i in enumerate(p))
        for flip in range(1 << k):
            G = F[:, q ^ flip]
            key = b''.join(sorted((g ^ g[0]).astype(np.uint8).tobytes() for g in G))
            best = key if best is None or key < best else best
    return k, best


def held(bodies, e, most=3):
    """Definition e with ports held at 0 or 1 until `most` are left: [(ports, outputs) as a body, ...]. A block of up to `most` ports is itself"""
    k, items, outs = bodies[e]
    if k <= most:
        return [bodies[e]]
    r = []
    for keep in itertools.combinations(range(k), most):
        rest = [p for p in range(k) if p not in keep]
        for v in range(1 << len(rest)):
            new = {p: (1, i, 0) for i, p in enumerate(keep)} | {p: (0, 0, 0) for p in rest}
            sign = {p: 0 for p in keep} | {p: v >> j & 1 for j, p in enumerate(rest)}
            f = lambda x: (*new[x[1]], x[3] ^ sign[x[1]]) if x[0] == 1 else tuple(x)
            r.append([most, [[c, [f(x) for x in args]] for c, args in items], [f(x) for x in outs]])
    return r


def learn(D, X, Y, nin, nout, seconds, seed, helped, start=None, heat=4., cool=.8, share=.4, draws=12, polish=3., low=1.):
    """compose.learn (arm nested, defaults); helped: definitions and pieces of the present program propose whole mains, kept beside the walk"""
    L, rng = C.new_work(D, 1.), np.random.default_rng(seed)
    C.seed_random(seed)
    P = C.from_lists(start or [[nin, [], [C.ZERO] * nout]], 0)
    now = C.total(P, L, D)
    best, value, log, begin = [a.copy() for a in P], now, np.zeros(10, np.int64), time.time()
    ask, other, seen, raw = Proposals(X, Y), np.random.default_rng([seed, 1]), {}, set()
    note = dict(named=None, piece=None, asked=0, full=0, wins=0, spent=0.)
    proposed = False
    for cycle in range(2):
        t0, end = time.time(), begin + seconds * (cycle + 1) / 2
        if cycle:
            C.restore(P, best)
            now = C.total(P, L, D)
        top = low if proposed else heat  # a proposed main is not melted again
        while time.time() < end:
            f = (time.time() - t0) / max(1e-9, end - t0)
            h = max(0., top * (1 - f / cool))
            now = C.sweep(P, L, D, h, now, True, True, 1, log, 15)
            now = C.structure_moves(P, L, D, h, now, rng, 'nested', 0, 6, log)
            if now < value - 1e-9:
                best, value, proposed = [a.copy() for a in P], now, False
            bodies = C.to_lists(P, L)
            if note['named'] is None and any(is_adder(bodies, e) for e in range(len(bodies) - 1)):
                note['named'] = time.time() - begin
            if not helped or note['spent'] > (share if not note['wins'] else share / 3) * (time.time() - begin):
                continue
            t = time.time()
            tries = [(bodies, e) for e in range(len(bodies) - 1)] + ([(start, e) for e in range(len(start) - 1)] if start and not note['asked'] else [])
            for _ in range(draws):
                r = C.abstract(bodies, other, True, 0)
                if r is not None:
                    tries.append((r[0], r[2]))
            tries = [(B[:e] + [d] + B[e + 1:], e) for B, e in tries if 2 <= B[e][0] <= 5 for d in held(B, e)]
            for B, e in tries:
                if not (2 <= B[e][0] <= 3 and len(B[e][2]) <= 4) or time.time() > end:
                    continue
                F = arguments.block_of(B, e).F
                if (F.shape, F.tobytes()) in raw:
                    continue
                raw.add((F.shape, F.tobytes()))
                key = canonical(F)
                if key in seen:
                    continue
                seen[key] = True
                note['asked'] += 1
                if note['piece'] is None and is_adder(B, e):
                    note['piece'] = time.time() - begin
                got = ask.main_of(B, e)
                if not got or any(o is None for o in got[1]):
                    continue
                note['full'] += 1
                new = B[:-1] + [[nin, [[16 + e, args] for _, args in got[0]], got[1]]]
                if not C.fits(new):
                    continue
                Q = C.from_lists(new, 0)
                z = C.total(Q, L, D)
                t1, won = time.time(), False
                while (g := (time.time() - t1) / polish) < 1 and time.time() < end:  # a short walk of its own, from low heat
                    g = max(0., low * (1 - g / cool))
                    z = C.structure_moves(Q, L, D, g, C.sweep(Q, L, D, g, z, True, True, 1, log, 15), other, 'nested', 0, 6, log)
                    if z < value - 1e-9:
                        best, value, won, proposed = [a.copy() for a in Q], z, True, True
                note['wins'] += won
            note['spent'] += time.time() - t
    C.restore(P, best)
    return C.to_lists(P, L), value, note


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', nargs='*', default=['7b'])
    p.add_argument('--way', nargs='*', default=['plain', 'help'])
    p.add_argument('--starts', type=int, nargs='*', default=[0])
    p.add_argument('--seconds', type=float, default=40.)
    p.add_argument('--base', type=int, default=1000)
    p.add_argument('--check', action='store_true')
    p.add_argument('--out', default='')
    a = p.parse_args()
    C.warm()
    Proposals(*cases(np.argwhere(np.ones((5, 5), bool)), 1)).explore(arguments.Block(np.eye(4, dtype=int)[:2]))
    every = np.argwhere(np.ones((10, 10), bool))
    X1, Y1 = cases(every, 16)
    if a.check:
        print('left out 7b', ' '.join(f'{u}{v}' for u, v in np.argwhere(~shown_pairs(7, 25, True))))
        print('left out 98f', ' '.join(f'{u}{v}' for u, v in np.argwhere(~shown_pairs(98, 25))))
        right, D = [C.full_adder(), C.adder(4, 4)], C.make_data(X1, Y1)
        print('right adder', C.score(right, D), 'is_adder', is_adder(right, 0), 'xor and', is_adder([[2, [[6, [(1, 0, 0, 0), (1, 1, 0, 0)]], [8, [(1, 0, 0, 0), (1, 1, 0, 0)]]], [(2, 0, 0, 0), (2, 1, 0, 0)]], right[1]], 0))
        t, ask = time.time(), Proposals(X1, Y1)
        new = ask.program([C.full_adder(), [8, [], [C.ZERO] * 5]], 0)
        print('main proposed from the block alone', C.score(new, D), C.errors(new, {'x': (X1, Y1)}), f'{time.time() - t:.2f} s', new[-1])
        for s in range(3):
            r, z, _ = C.learn(D, 8, 5, 20., 100 + s, 'nested', right, heat=1.)
            print('shortened', z, C.score(r, D))
        return
    done = []
    for split in a.split:
        full = split == '7a'
        shown = shown_pairs(int(split[:-1]), 25, split[-1] == 'b') | full
        X, Y = cases(np.argwhere(shown), 16)
        D, T = C.make_data(X, Y), {'shown': (X, Y), 'all': (X1[:, ::16], Y1[:, ::16])}
        for way in a.way:
            for s in a.starts:
                t = time.time()
                start = [C.full_adder(), [8, [[16, [(1, 0, 0, 0), (1, 4, 0, 0), C.ZERO]]], [(2, 0, 0, 0)] + [C.ZERO] * 4]] if way == 'given' else None
                r, z, w = learn(D, X, Y, 8, 5, a.seconds, a.base + s, way != 'plain', start)
                nats, e = C.score(r, D)[1], C.errors(r, T)
                new = e['all'][1]  # percent of the 100 pairs = pairs
                print(f'{split} {way} start {s} | nats {nats:.1f} shown wrong {e["shown"][1]:.1f}% pairs wrong {new:.0f} | adder defined {any(is_adder(r, b) for b in range(len(r) - 1))} {w["named"] and round(w["named"], 1)} piece {w["piece"] and round(w["piece"], 1)} | '
                      f'main {len(r[-1][1])} items {sum(k >= 16 for k, _ in r[-1][1])} calls | asked {w["asked"]} full {w["full"]} wins {w["wins"]} in {w["spent"]:.1f} s '
                      f'| {time.time() - t:.0f} s', flush=True)
                done.append((split, way, s, nats, e, w, r))
                if a.out:
                    pickle.dump(done, open(a.out, 'wb'))


if __name__ == '__main__':
    main()
