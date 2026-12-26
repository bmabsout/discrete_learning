"""
The derivative through a block. A chain of calls of one given block stands at the answers, its other inputs are open: coins with learned rates, summed out exactly. For every open input
D = ln likelihood(1) - ln likelihood(0) per example; a signal there is worth sum s D: one table scores all calls of all definitions.
"""
import itertools, math, time
import numpy as np
from numba import njit
import compose as C
CALL, WIRE = 20., 3.  # rough code of a call and of an input of main, in the search only


@njit(cache=True)
def em(T, U, P, known, Y, tail, first, r, iters, D):
    """
    T[c, v]: next carry, U[c, v]: answer of the block for carry c and open inputs v. P[i, j]: rates; known[i, j, e]: 0 1, or -1 open. tail: the last carry is an answer too.
    first: the first carry is 1 with this rate (0: constant 0). Changes P. If D has size, D[i, j, e] is filled. Returns -ln likelihood and r
    """
    n, m, E = known.shape; V = 1 << m
    f, g, w = np.zeros((n + 1, 2)), np.zeros((n + 1, 2)), np.zeros((n, V)); last = 1e18; L = 0.
    for it in range(iters):
        cnt = np.zeros((n, m)); L = flips = 0.
        for e in range(E):
            for i in range(n):
                w[i, 0] = 1.
                for j in range(m):
                    k = known[i, j, e]; p1 = P[i, j] if k < 0 else float(k)
                    for v in range(1 << j):
                        w[i, v | 1 << j] = w[i, v] * p1; w[i, v] *= 1 - p1
            f[:] = 0; f[0, 0], f[0, 1] = 1 - first, first
            for i in range(n):
                for c in range(2):
                    if f[i, c]:
                        for v in range(V):
                            f[i + 1, T[c, v]] += f[i, c] * w[i, v] * (1 - r if U[c, v] == Y[i, e] else r)
            for c in range(2): g[n, c] = (1 - r if c == Y[n, e] else r) if tail else 1.
            Z = f[n, 0] * g[n, 0] + f[n, 1] * g[n, 1]; L -= math.log(Z)
            if tail: flips += f[n, 1 - Y[n, e]] * r / Z
            for i in range(n - 1, -1, -1):
                g[i, :] = 0
                for c in range(2):
                    for v in range(V):
                        bad = U[c, v] != Y[i, e]
                        x = w[i, v] * (r if bad else 1 - r) * g[i + 1, T[c, v]]; g[i, c] += x
                        x *= f[i, c] / Z
                        if bad: flips += x
                        for j in range(m):
                            if v >> j & 1: cnt[i, j] += x
            if D.size:
                for i in range(n):
                    for j in range(m):
                        if known[i, j, e] < 0:
                            on = off = 0.
                            for c in range(2):
                                for v in range(V):
                                    x = f[i, c] * w[i, v] * (1 - r if U[c, v] == Y[i, e] else r) * g[i + 1, T[c, v]]
                                    if v >> j & 1: on += x
                                    else: off += x
                            D[i, j, e] = math.log((on + 1e-300) / P[i, j]) - math.log((off + 1e-300) / (1 - P[i, j]))
        if D.size: break
        for i in range(n):
            for j in range(m):
                if known[i, j, 0] < 0: P[i, j] = min(max(cnt[i, j] / E, .02), .98)
        r = min(max(flips / ((n + tail) * E), 1e-4), .5)
        if last - L < 1e-3: break
        last = L
    return L, r


@njit(cache=True)
def score_calls(lists, X, F, D, place):
    """best placement of the outputs of every call on two different open inputs (or one): value, slot of output 0, of output 1 (-1: not used). D: (open inputs, examples). place: the call each
    open input belongs to; two outputs on the same one would be counted twice, so that is left to a later step"""
    n, k = lists.shape; m, E = D.shape; no, V = F.shape
    r = np.zeros((n, 1 + no)); pat = np.zeros(E, np.int64); H = np.zeros((m, V)); s = np.zeros((no, m))
    for a in range(n):
        pat[:] = 0
        for p in range(k):
            x = X[lists[a, p]]
            for e in range(E): pat[e] |= x[e] << p
        H[:] = 0
        for i in range(m):
            for e in range(E): H[i, pat[e]] += D[i, e]
        for o in range(no):
            for i in range(m):
                t = 0.
                for v in range(V): t += F[o, v] * H[i, v]
                s[o, i] = t
        best = -1e18; r[a, 1:] = -1
        for i in range(m):
            for o in range(no):
                if s[o, i] > best:
                    best = s[o, i]; r[a, 1:] = -1; r[a, 1 + o] = i
            if no == 2:
                for j in range(m):
                    if place[j] != place[i] and s[0, i] + s[1, j] > best: best = s[0, i] + s[1, j]; r[a, 1], r[a, 2] = i, j
        r[a, 0] = best
    return r


class Through:
    def __init__(self, blocks, X, Y, seed=0):
        """blocks: definitions of gates as lists"""
        self.B, self.X, self.Y, self.E = blocks, X.astype(np.int64), Y.astype(np.int64), X.shape[1]
        self.F = [np.array(C.run_plain([b], 0, [v for v in C.bits_of(np.arange(1 << b[0]), b[0])]), float) for b in blocks]
        self.lists = [np.array(list(itertools.permutations(range(len(X)), b[0]))) if math.perm(len(X), b[0]) <= 200000 else np.zeros((0, b[0]), int) for b in blocks]
        self.rng = np.random.default_rng([seed, 21]); self.rate = .5 * math.log(self.E)

    def tables(self, ch):
        b, pc, oc, os_, way, tail, first = ch; k = self.B[b][0]; v = np.arange(1 << (k - 1))
        full = lambda c: (v & ((1 << pc) - 1)) | c << pc | (v >> pc) << (pc + 1)
        F = self.F[b].astype(int)
        return np.array([F[oc][full(c)] for c in (0, 1)]), np.array([F[os_][full(c)] for c in (0, 1)])

    def same(self, ch):
        """the same for chains that differ in the order of the open ports"""
        T, U = self.tables(ch); m = self.B[ch[0]][0] - 1; v = np.arange(1 << m)
        return min(np.concatenate([T[:, q], U[:, q]]).tobytes() for p in itertools.permutations(range(m)) for q in [sum((v >> i & 1) << j for i, j in enumerate(p))]), ch[4:]

    def fit(self, ch, known, P, r, iters, some=None):
        T, U = self.tables(ch); Y = self.Y[::ch[4]]; none = np.zeros((0, 0, 0)); P = P.copy()
        if some: known, Y = known[:, :, :some], Y[:, :some]
        L, r = em(T, U, P, known, np.ascontiguousarray(Y), ch[5], .5 if ch[6] else 0., r, iters, none)
        return L + self.rate * ((known[:, :, 0] < 0).sum() + 1), P, r

    def chains(self):
        r, K, seen = [], len(self.Y), set()
        for b, (k, _, outs) in enumerate(self.B):
            for pc in range(k):
                for oc, os_ in itertools.permutations(range(len(outs)), 2):
                    for way in (1, -1):
                        for tail in (1, 0):
                            for first in (0,):
                                ch = (b, pc, oc, os_, way, tail, first); n = K - tail
                                key = self.same(ch)
                                if key in seen: continue
                                seen.add(key)
                                r.append((self.fit(ch, np.full((n, k - 1, self.E), -1), self.rng.uniform(.35, .65, (n, k - 1)), .1, 12, 150)[0], ch))
        r.sort(); out = []
        for _, ch in r[:8]:
            n, k = K - ch[5], self.B[ch[0]][0]; known = np.full((n, k - 1, self.E), -1)
            z, P, q = min((self.fit(ch, known, self.rng.uniform(.3, .7, (n, k - 1)), .1, 100) for _ in range(3)), key=lambda x: x[0])
            out.append((z, ch, known, P, q, {}, {}))  # value, chain, known, rates, flips, calls: (block, list) -> 0, placed: (i, j) -> signal
        return sorted(out, key=lambda x: x[0])

    def grow(self, st, top=60, keep=5):
        z, ch, known, P, r, calls, placed = st
        top = top if placed else 5 * top  # the first call is the hardest to see
        T, U = self.tables(ch); D = np.zeros(known.shape); em(T, U, P.copy(), known, np.ascontiguousarray(self.Y[::ch[4]]), ch[5], .5 if ch[6] else 0., max(r, .03), 1, D)
        free = [(i, j) for i in range(known.shape[0]) for j in range(known.shape[1]) if known[i, j, 0] < 0]
        if not free: return []
        D = np.array([D[i, j] for i, j in free]); base = np.array([np.log1p(P[i, j] * (np.exp(np.clip(d, -50, 50)) - 1)) for (i, j), d in zip(free, D)]).sum(1)
        cand = []
        s = self.X @ D.T - base  # an input of main itself
        for x, i in np.argwhere(s > WIRE): cand.append((s[x, i] - WIRE, None, ((int(i), ('in', int(x))),)))
        for b, F in enumerate(self.F):
            if not len(self.lists[b]) or len(F) > 2: continue
            v = score_calls(self.lists[b], self.X, F, D, np.array([i for i, _ in free]))
            for rank, a in enumerate(np.argsort(-v[:, 0])[:top]):
                l = tuple(int(q) for q in self.lists[b][a]); put = tuple((int(v[a, 1 + o]), ('call', b, l, o)) for o in range(len(F)) if v[a, 1 + o] >= 0)
                cand.append((v[a, 0] - sum(base[i] for i, _ in put) - (0 if (b, l) in calls else CALL), (b, l), put))
                if len(put) == 2 and rank < 10:
                    for q in put: cand.append((cand[-1][0] - 1e-3, (b, l), (q,)))
        cand.sort(key=lambda c: -c[0]); out, seen = [], set()
        for _, call, put in cand[:top]:
            new, at = known.copy(), dict(placed)
            for i, sig in put:
                new[free[i]] = self.X[sig[1]] if sig[0] == 'in' else self.F[sig[1]][sig[3]].astype(int)[sum(self.X[x] << p for p, x in enumerate(sig[2]))]; at[free[i]] = sig
            y, P2, r2 = self.fit(ch, new, P, max(r, .01), 25)
            y += self.code(at)
            if round(y, 5) not in seen: seen.add(round(y, 5)); out.append((y, ch, new, P2, r2, {**calls, call: 0} if call else calls, at))
        return sorted(out, key=lambda x: x[0])[:keep]

    def code(self, placed):
        return CALL * len({s[1:3] for s in placed.values() if s[0] == 'call'}) + WIRE * sum(s[0] == 'in' for s in placed.values())

    def search(self, end, beam=8):
        """searches from new random rates until one explains all, or the time is over"""
        t, best, self.note = time.time(), None, dict(tries=[])
        while best is None or time.time() < end:
            t1 = time.time(); start = self.chains(); states = start[:3]; top, steps = start[0], []
            while time.time() < end:
                pool, seen = [], set()
                for s in sorted((n for s in states if time.time() < end for n in self.grow(s)), key=lambda x: x[0]):
                    if round(s[0], 4) not in seen: seen.add(round(s[0], 4)); pool.append(s)
                if not pool or pool[0][0] > top[0] - 1e-6: break
                states = pool[:beam]; top = states[0]; steps.append(round(top[0]))
            left = int((top[2][:, :, 0] < 0).sum())
            self.note['tries'].append((round(time.time() - t1, 1), top[1], left, round(top[4], 4), steps))
            if best is None or top[0] < best[0]: best = top
            if left == 0 and top[4] < .002: break
        self.note['value'], self.note['time'], self.note['chain'] = best[0], round(time.time() - t, 1), best[1]
        return self.program(best), self.note

    def program(self, st):
        z, ch, known, P, r, calls, placed = st; b, pc, oc, os_, way, tail, first = ch; at, items = {}, []
        for s in placed.values():
            if s[0] == 'call' and s[1:3] not in at: at[s[1:3]] = len(items); items.append([16 + s[1], [(1, x, 0, 0) for x in s[2]]])
        carry, outs = C.ZERO, []
        for i in range(known.shape[0]):
            a = []
            for j in range(known.shape[1]):
                s = placed.get((i, j)); a.append((0, 0, 0, int(P[i, j] > .5)) if s is None else (1, s[1], 0, 0) if s[0] == 'in' else (2, at[s[1:3]], s[3], 0))
            a.insert(pc, carry); items.append([16 + b, a]); outs.append((2, len(items) - 1, os_, 0)); carry = (2, len(items) - 1, oc, 0)
        if tail: outs.append(carry)
        return list(self.B) + [[len(self.X), items, outs[::way]]]
