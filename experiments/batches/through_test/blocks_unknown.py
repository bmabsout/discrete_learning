"""
A block nobody has seen, learned through a known one. A chain of calls of a known block stands at the answers; every open input is a coin. The unknown block S (5 inputs, 2 outputs) is a table
with a rate per entry, the same in all its calls. Its calls are found one by one from the ends alone.
"""
import itertools, math, time
import numpy as np
from numba import njit
import compose as C
import through


@njit(cache=True)
def fit(T, U, pat, slot, q, P, Y, r, iters, tol, D, hard=False):
    """
    em on the exact likelihood. pat[c, e]: row of call c in example e. slot[c, o]: open input (m * position + port) that output o of call c feeds. q[o, v]: rates of the table, P[s]: rates of the other
    open inputs (both changed). D[s, e] is filled: ln likelihood(1) - ln likelihood(0) of every open input, given all else. Returns ln likelihood, r
    """
    n, E = Y.shape[0] - 1, Y.shape[1]; V = T.shape[1]; m = 1; nc = len(pat); O, W = q.shape
    while 1 << m < V: m += 1
    S = n * m; out, call = np.full(S, -1), np.zeros(S, np.int64)
    for c in range(nc):
        for o in range(O): out[slot[c, o]] = o; call[slot[c, o]] = c
    f, g, w, R = np.zeros((n + 1, 2)), np.zeros((n + 1, 2)), np.zeros((n, V)), np.zeros(S); last = -1e18; L = 0.
    for it in range(iters):
        a, cnt, b = np.full((O, W), .3), np.full((O, W), .6), np.zeros(S); L = flips = 0.
        for e in range(E):
            for s in range(S): R[s] = min(max(q[out[s], pat[call[s], e]], .003), .997) if out[s] >= 0 else P[s]
            for i in range(n):
                w[i, 0] = 1.
                for j in range(m):
                    p1 = R[i * m + j]
                    for v in range(1 << j): w[i, v | 1 << j] = w[i, v] * p1; w[i, v] *= 1 - p1
            f[:] = 0; f[0, 0] = 1
            for i in range(n):
                for c in range(2):
                    if f[i, c]:
                        for v in range(V): f[i + 1, T[c, v]] += f[i, c] * w[i, v] * (1 - r if U[c, v] == Y[i, e] else r)
            for c in range(2): g[n, c] = 1 - r if c == Y[n, e] else r
            Z = f[n, 0] * g[n, 0] + f[n, 1] * g[n, 1]; L += math.log(Z); flips += f[n, 1 - Y[n, e]] * r / Z
            for i in range(n - 1, -1, -1):
                g[i, 0] = g[i, 1] = 0.
                for j in range(m): D[i * m + j, e] = 0.
                for c in range(2):
                    for v in range(V):
                        bad = U[c, v] != Y[i, e]; x = w[i, v] * (r if bad else 1 - r) * g[i + 1, T[c, v]]; g[i, c] += x; x *= f[i, c] / Z
                        if bad: flips += x
                        for j in range(m):
                            if v >> j & 1: D[i * m + j, e] += x
            for s in range(S):
                x = D[s, e]
                if out[s] >= 0: v = pat[call[s], e]; a[out[s], v] += x; cnt[out[s], v] += 1
                else: b[s] += x
                x = min(max(x, 1e-13), 1 - 1e-13); D[s, e] = math.log(x / (1 - x)) - math.log(R[s] / (1 - R[s]))
        if L - last < tol and it > 2 or it == iters - 1: break
        last = L
        for o in range(O):
            for v in range(W): q[o, v] = a[o, v] / cnt[o, v]
        for s in range(S):
            if out[s] < 0: P[s] = min(max(b[s] / E, .02), .98) if not hard else .998 if b[s] > E / 2 else .002
        r = min(max(flips / ((n + 1) * E), 1e-3), .5)
    return L, r


@njit(cache=True)
def scan(lists, X, D, base, G):
    """
    Entries are 0 or 1. D[s, e]: evidence for a 1 at open input s, base[s]: what a table of zeros gives there over the coin. G[o, v]: evidence for a 1 in entry (o, v) from the calls so far.
    [list, o, s]: ln of the averaged likelihood over the entries, new and old evidence added, minus the old one alone
    """
    K, k = lists.shape; S, E = D.shape; O, V = G.shape; r = np.zeros((K, O, S), np.float32); h = np.zeros(V); p = np.zeros(E, np.int64)
    soft = lambda x: x if x > 20 else 0. if x < -20 else math.log1p(math.exp(x))
    old = np.array([sum([soft(x) for x in G[o]]) for o in range(O)])
    for a in range(K):
        p[:] = 0
        for j in range(k):
            for e in range(E): p[e] |= X[lists[a, j], e] << j
        for s in range(S):
            h[:] = 0
            for e in range(E): h[p[e]] += D[s, e]
            for o in range(O):
                t = base[s] - old[o]
                for v in range(V): t += soft(h[v] + G[o, v])
                r[a, o, s] = t
    return r


class Unknown:
    def __init__(self, known, X, Y, seed, k=5, log=None, way='tied'):
        """way: tied, own (control: every call its own table), constant (control: open inputs are constants, not coins)"""
        self.way = way; self.W = (1 << k) * (5 if way == 'own' else 1)
        self.X, self.E, self.n = X.astype(np.int64), X.shape[1], len(X); self.known, self.rng, self.k = known, np.random.default_rng([seed, 31]), k
        self.sets = np.array(list(itertools.combinations(range(self.n), k))); self.lists = np.array(list(itertools.permutations(range(self.n), k)))
        t = through.Through([known], X, Y, seed); self.ch = next(s[1] for s in t.chains() if s[1][5]); self.T, self.U = t.tables(self.ch); self.Y = np.ascontiguousarray(Y[::self.ch[4]]).astype(np.int64)
        self.m = known[0] - 1; self.S = self.m * (len(Y) - 1); self.log = log or (lambda *a: None)

    def row(self, i): return i * (1 << self.k) if self.way == 'own' else 0

    def pat(self, l): return sum(self.X[x] << j for j, x in enumerate(l))

    def fit(self, calls, q, P, r, iters, tol=1e-2):
        pat = np.array([self.pat(c[0]) + self.row(i) for i, c in enumerate(calls)], np.int64).reshape(len(calls), self.E); slot = np.array([c[1:] for c in calls], np.int64).reshape(len(calls), 2); q, P, D = q.copy(), P.copy(), np.zeros((self.S, self.E))
        L, r = fit(self.T, self.U, pat, slot, q, P, self.Y, r, iters, tol, D, self.way == 'constant'); rows = np.bincount(pat.ravel(), minlength=self.W) if calls else np.zeros(1)
        code = .5 * math.log(self.E) * (self.S - 2 * len(calls)) + np.log(np.maximum(rows, 1)).sum() + (math.log(len(self.sets)) if calls else 0) + max(len(calls) - 1, 0) * math.log(len(self.lists if self.way != 'own' else self.sets))
        return dict(net=L - code, L=L, calls=calls, q=q, P=P, r=r, D=D, pat=pat)

    def key(self, f): return frozenset(f['calls'][0][0]), frozenset(x // self.m for x in f['calls'][0][1:])

    def coins(self, tries=5):
        return max((self.fit([], np.full((2, self.W), .5), self.rng.uniform(.3, .7, self.S), .1, 200) for _ in range(tries)), key=lambda f: f['L'])

    def extend(self, f, lists, first, second, keep):
        """the best programs with one more call"""
        G = np.zeros((2, self.W)); at = self.row(len(f['calls'])); lists = lists if self.way != 'own' else self.sets
        for c, (l, *slots) in enumerate(f['calls']):
            for o, s in enumerate(slots): G[o] += np.bincount(f['pat'][c], f['D'][s], self.W)
        used = {s for c in f['calls'] for s in c[1:]}; free = [s for s in range(self.S) if s not in used]; D = np.clip(f['D'][free], -25, 25)
        base = -np.log(f['P'][free][:, None] * np.exp(D) + 1 - f['P'][free][:, None]).sum(1); s = scan(lists, self.X, D, base, np.ascontiguousarray(G[:, at:at + (1 << self.k)])); cand = []
        for x, i in enumerate(free):
            for y, j in enumerate(free):
                if i // self.m != j // self.m and (f['calls'] or i > j):
                    v = s[:, 0, x] + s[:, 1, y]; top = np.argpartition(-v, min(first, len(v) - 1))[:first]; cand += [(v[a], a, i, j, x, y) for a in top]
        cand.sort(key=lambda c: -c[0]); short, seen = [], set()
        for _, a, i, j, x, y in cand[:first]:
            l = tuple(int(v) for v in lists[a]); p = self.pat(l) + at; g = G + np.array([np.bincount(p, D[x], self.W), np.bincount(p, D[y], self.W)])
            q = .5 + .45 * np.tanh(g / 4)  # the entries as both, old and new evidence, want them
            short.append(self.fit(f['calls'] + [(l, i, j)], q, f['P'], max(f['r'], .02), 6))
        short.sort(key=lambda f: -f['net']); out = []
        for h in short[:second]:  # of first calls, one for each set and places: the others are mirror images
            h = self.fit(h['calls'], h['q'], h['P'], h['r'], 60); key = round(h['L'], 1) if f['calls'] else self.key(h)
            if key not in seen: seen.add(key); out.append(h)
        return sorted(out, key=lambda f: -f['net'])[:keep]

    def complete(self, f, end, width=3):
        beam = [f]
        while len(beam[0]['calls']) * 2 < self.S and time.time() < end:
            new = sorted((h for b in beam for h in self.extend(b, self.lists, 200, 30, width)), key=lambda f: -f['net'])[:width]
            if not new: break  # the open inputs left belong to one place
            beam = new
        return beam[0]

    def repair(self, f, end):
        """takes one call out, or two, and looks for others, while that helps"""
        again = True
        while again and time.time() < end and not self.right(f):
            again = False
            for out in [(c,) for c in range(len(f['calls']))] + list(itertools.combinations(range(len(f['calls'])), 2)):
                if time.time() > end: break
                g = self.fit([c for i, c in enumerate(f['calls']) if i not in out], f['q'], f['P'], max(f['r'], .02), 30); g = self.complete(g, end, 1 if len(out) == 1 else 2)
                if g['net'] > f['net'] + 1: f, again = g, True; break
        return f

    def right(self, f):
        """no wrong answer on the examples, with the entries rounded"""
        if 2 * len(f['calls']) < self.S: return False
        s, c, bad = np.zeros((self.S, self.E), int), np.zeros(self.E, int), 0
        for p, call in zip(f['pat'], f['calls']):
            for o, x in enumerate(call[1:]): s[x] = f['q'][o][p] > .5
        for i in range(len(self.Y) - 1): v = sum(s[i * self.m + j] << j for j in range(self.m)); bad += (self.U[c, v] != self.Y[i]).sum(); c = self.T[c, v]
        return bad + (c != self.Y[-1]).sum() == 0

    def search(self, end, firsts=30, jump=150.):
        t0, rnd = time.time(), 0; self.best, self.done = None, set()
        coins = self.coins(); pool, seen = [], set()
        while time.time() < end:  # every round takes further first calls, finishes further pairs and repairs weaker programs
            rnd += 1; F = [(k, f) for f in self.extend(coins, self.sets, 400 * rnd, 200 * rnd, firsts * rnd) for k in [self.key(f)] if k not in seen]; seen |= {k for k, _ in F}
            self.log('firsts', round(time.time() - t0), rnd, [round(f['net'] - coins['net']) for _, f in F[:8]], [f for _, f in F])
            for a, (_, f) in enumerate(F):
                if time.time() > end: break
                new = self.extend(f, self.lists, 400, 40, 3); pool += [(h, a) for h in new[:2]]
                if new and new[0]['net'] - f['net'] > jump and self.finish(new[0], coins, t0, end, a, 500 - 100 * rnd): return self.best, True
            pool.sort(key=lambda x: -x[0]['net']); now, pool = pool[:12], pool[12:]
            for h, a in now:
                if time.time() > end: break
                if self.finish(h, coins, t0, end, a, 500 - 100 * rnd): return self.best, True
            self.log('round over', round(time.time() - t0), rnd, None, [])
        return self.best, False

    def finish(self, f, coins, t0, end, a, worth):
        key = round(f['L'], 1)
        if key in self.done: return False
        self.done.add(key); g = self.complete(f, end); z = g['net'] - coins['net']; self.log('complete', round(time.time() - t0), a, round(z), [f, g])
        if z > worth and not self.right(g): g = self.repair(g, end); self.log('repair', round(time.time() - t0), a, round(g['net'] - coins['net']), [g])
        if self.best is None or g['net'] > self.best['net']: self.best = g
        return self.right(g)

    def answers(self, f, X):
        """the program with the entries and the open inputs rounded, on other inputs"""
        s, c, r = np.repeat((f['P'] > .5).astype(int)[:, None], X.shape[1], 1), np.zeros(X.shape[1], int), []
        for i, call in enumerate(f['calls']):
            p = sum(X[x].astype(int) << j for j, x in enumerate(call[0])) + self.row(i)
            for o, x in enumerate(call[1:]): s[x] = f['q'][o][p] > .5
        for i in range(len(self.Y) - 1): v = sum(s[i * self.m + j] << j for j in range(self.m)); r.append(self.U[c, v]); c = self.T[c, v]
        return np.array(r + [c])[::self.ch[4]]

    def program(self, f, seconds=8, seed=0):
        """the table as gates, then main"""
        z = np.array(C.bits_of(np.arange(1 << self.k), self.k)).astype(np.uint8); want = (f['q'] > .5).astype(np.uint8); D = C.make_data(np.tile(z, 16), np.tile(want, 16))
        for a in range(4):
            r = list(C.learn(D, self.k, 2, seconds, 7000 + 10 * seed + a, 'nested')[0])
            while any(k >= 16 for k, _ in r[-1][1]): r = C.inline(r, len(r) - 1, {j for j, (k, _) in enumerate(r[-1][1]) if k >= 16})
            if (np.array(C.run_plain([r[-1]], 0, list(z))) == want).all(): break
        items, at = [[16, [(1, x, 0, 0) for x in c[0]]] for c in f['calls']], {s: (c, o) for c, call in enumerate(f['calls']) for o, s in enumerate(call[1:])}
        b, pc, oc, os_, way, _, _ = self.ch; carry, outs = C.ZERO, []
        for i in range(len(self.Y) - 1):
            a = [(2, *at[s], 0) if s in at else (0, 0, 0, int(f['P'][s] > .5)) for s in range(i * self.m, (i + 1) * self.m)]; a.insert(pc, carry); items.append([17, a]); outs.append((2, len(items) - 1, os_, 0)); carry = (2, len(items) - 1, oc, 0)
        outs.append(carry); return [r[-1], self.known, [self.n, items, outs[::way]]]
