"""
g learned by a local rule. Tasks use g in turn, one example at a time, each example once. For the entry v of g that was used and every output j, the task sends back
   m = its own loss on this example if output j were flipped, minus its loss now, in units of UNIT nats, rounded, within +-CLIP.
g keeps one counter per (entry, output) between -C and C, C = 2^(bits - 1) - 1, adds m, and flips that output of that entry when the counter is at or below -threshold; then the counter is 0.
g sees no task names, no totals, no other examples. Wires of g and K are told. Readers:
 local: per task a counter in +-31 for every cell (choice s of other bits, symbol, other bits), plus one leaky score per choice s (how well it predicted so far). Nothing is stored; counts made under an older g stay wrong until they are outvoted
 exact: the task keeps its own examples and recounts them under the present g (its exact averaged reader); g is still learned by the counters
  python shared_local.py run T E seed ...
"""
import json, sys, time
from shared_function import *
RL = .1


@njit(cache=True)
def pred(d, L, y, rates, w):
    """chance of answer y (+1 or -1) in a cell with count d; w: weights of the noise rates"""
    p = 0.
    for r in range(len(rates)):
        t = 1 / (1 + math.exp(min(700., max(-700., -d * math.log((1 - rates[r]) / rates[r]))))); p += w[r] * (t * (1 - rates[r]) + (1 - t) * rates[r])
    return p if y > 0 else 1 - p


@njit(cache=True)
def stream(order, V, X, Y, sub, lp, lr, H, rates, k, C, threshold, unit, clip, exact, leak, g):
    """order: (steps, 2) task and example. V[t, e]: entry used. Returns g and the number of flips"""
    T, S = len(X), len(sub); K = 1 << k; R = len(rates); cnt = np.zeros((len(g), k), np.int64); d = np.zeros((T, S, K, 1 << sub.shape[1]), np.int32); D = np.zeros((T, S, len(g), 1 << sub.shape[1]), np.int32)
    ev = np.zeros((T, S)); Z = np.zeros((T, S, R)); flips = 0; cs = np.zeros(S, np.int64); w = np.zeros((S, R)); one = np.array([1.]); r1 = np.array([.1]); p = np.zeros(K)
    for i in range(len(order)):
        t, e = order[i]; v = V[t, e]; y = 2 * Y[t, e] - 1; a = g[v]
        for s in range(S):
            c = 0
            for j in range(sub.shape[1]):
                if sub[s, j] >= 0: c |= X[t, sub[s, j], e] << j
            cs[s] = c
        # the task's weights of its explanations, from what it has seen before this example
        m = -1e300
        for s in range(S):
            for r in range(R if exact else 1): w[s, r] = Z[t, s, r] + lp[s] + lr[r] if exact else ev[t, s] + lp[s]; m = max(m, w[s, r])
        z = 0.
        for s in range(S):
            for r in range(R if exact else 1): w[s, r] = math.exp(w[s, r] - m); z += w[s, r]
        p[:] = 0
        for q in range(K):
            if q != a and bin1(q ^ a) != 1: continue
            for s in range(S):
                if exact:
                    x = 0.
                    for r in range(R): x += w[s, r]
                    if x > 1e-4 * z: p[q] += pred(d[t, s, q, cs[s]], 0, y, rates, w[s])
                elif w[s, 0] > 1e-4 * z: p[q] += w[s, 0] * pred(d[t, s, q, cs[s]], 0, y, r1, one)
            p[q] /= z
        for j in range(k):  # the messages to g
            x = -math.log(max(p[a ^ 1 << j], 1e-9)) + math.log(max(p[a], 1e-9)); x = min(clip, max(-clip, round(x / unit))); cnt[v, j] = min(C, max(-C, cnt[v, j] + int(x)))
        # the task's own learning
        for s in range(S):
            c = cs[s]
            if exact:
                b = abs(d[t, s, a, c]); d[t, s, a, c] += y; D[t, s, v, c] += y
                for r in range(R): Z[t, s, r] += H[abs(d[t, s, a, c]), r] - H[b, r]
            else:
                ev[t, s] = leak * ev[t, s] + math.log(pred(d[t, s, a, c], 0, y, r1, one)); d[t, s, a, c] = min(31, max(-31, d[t, s, a, c] + y))
        n = a
        for j in range(k):
            if cnt[v, j] <= -threshold: n ^= 1 << j; cnt[v, j] = 0; flips += 1
        if n != a:
            g[v] = n
            if exact:
                for u in range(T):
                    for s in range(S):
                        for c in range(D.shape[3]):
                            x = D[u, s, v, c]
                            if x:
                                for side in range(2):
                                    q = n if side else a; h = x if side else -x
                                    b = abs(d[u, s, q, c]); d[u, s, q, c] += h
                                    for r in range(R): Z[u, s, r] += H[abs(d[u, s, q, c]), r] - H[b, r]
    return g, flips


@njit(cache=True)
def bin1(x):
    n = 0
    while x: n += x & 1; x >>= 1
    return n


def orders(kind, T, E, rng, passes=1):
    """mixed; blocks; or a number: each task's examples in pieces of that length, the pieces of all tasks in random order"""
    r = []
    if not isinstance(kind, str):
        c = [(t, i) for t in range(T) for i in range(0, E, kind)]; return np.array([(c[j][0], e) for j in rng.permutation(len(c)) for e in range(c[j][1], min(E, c[j][1] + kind))])
    for _ in range(passes):
        if kind == 'mixed': o = np.array([(t, e) for t in range(T) for e in range(E)])[rng.permutation(T * E)]
        else: o = np.array([(t, e) for t in range(T) for e in range(E)])                    # blocks: all of task 0, then all of task 1, ...
        r.append(o)
    return np.concatenate(r)


def setting(ts, w, o, seed, bits=7, threshold=8, unit=.25, clip=7, reader='local', leak=.98):
    D, sub, lp = ts.view(w.S); V = np.array([column(x, w.S) for x in ts.X]); g = np.random.default_rng([seed, 6]).integers(0, w.K, 1 << w.n)
    return stream(o, V, ts.X, ts.Y, sub, lp, ts.lr, ts.H, RATES, w.k, (1 << (bits - 1)) - 1, threshold, unit, clip, reader == 'exact', leak, g)


def make(T, E, seed, n=5, k=2, split=False):
    """split: the first half of the tasks can only see output 0 of g, the second half only output 1"""
    w = World(seed, n, k); fs = [w.task() for _ in range(T)]
    if split:
        for t in range(T):
            S, g, c, _ = fs[t]; F = reader(w.rng, 2, len(c)); fs[t] = S, g, c, F[:, [q >> (t >= T // 2) & 1 for q in range(4)]]
    d = [w.data(f, E) for f in fs]; return w, fs, Tasks(np.array([a for a, _ in d]), np.array([b for _, b in d]))
