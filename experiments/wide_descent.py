"""
Wide repeated cells (many two-input gates per cell, many votes per output bit), learned with the step of
shared_scaling.learn / discover_sharing.learn: the exact effects of flipping one gate in one cell for every
case, a best wire and table for each of many slots at once, the changes tried together (then half of them, or
one after the other with `single`). numba, no limit on K or the number of votes.

A circuit is A, B, T of shape (patterns, K): cell i uses pattern pat[i] (all 0: one pattern for every cell,
the repeated circuit; pat[i] = i: every cell its own gates). Layouts and data as in repeat_exchange.py.
  python wide_descent.py check
"""
import math, sys, time
import numpy as np
from numba import njit, prange, get_num_threads, get_thread_id
import repeat_exchange as rx
from pair_descent import rd

NEEDS = np.array([0, 3, 3, 2, 3, 1, 3, 3, 3, 3, 1, 3, 2, 3, 3, 0], np.int64)  # inputs a table reads: 1 a, 2 b


def pack(Z):
    """bits (rows, C) to words (rows, ceil(C / 64))"""
    C = Z.shape[1]; W = (C + 63) // 64; P = np.zeros((Z.shape[0], W * 64), np.uint64); P[:, :C] = Z
    return (P.reshape(len(Z), W, 64) << np.arange(64, dtype=np.uint64)).sum(2).astype(np.uint64)


@njit(cache=True, inline='always')
def gate(t, x, y):
    r = np.uint64(0)
    if t & 1: r |= ~x & ~y
    if t & 2: r |= x & ~y
    if t & 4: r |= ~x & y
    if t & 8: r |= x & y
    return r


@njit(cache=True)
def forward(d, K, ad, pat, A, B, T, V):
    M, W = ad.shape[0], V.shape[1]
    for i in range(M):
        p = pat[i]
        for k in range(K):
            a, b, o = ad[i, A[p, k]], ad[i, B[p, k]], d + i * K + k
            for w in range(W): V[o, w] = gate(T[p, k], V[a, w], V[b, w])


@njit(cache=True)
def liveness(d, K, ad, pat, A, B, T, vo, live):
    live[:] = False
    M = ad.shape[0]
    for i in range(M - 1, -1, -1):
        p = pat[i]
        for k in range(K - 1, -1, -1):
            g = d + i * K + k
            if vo[i, k] >= 0: live[g] = True
            if live[g]:
                q = NEEDS[T[p, k]]
                if q & 1: live[ad[i, A[p, k]]] = True
                if q & 2: live[ad[i, B[p, k]]] = True


@njit(cache=True)
def counts(d, K, V, vo, cellof, votes, Y, C, cnt):
    """right votes of every output bit and case"""
    J = Y.shape[0]
    for j in range(J):
        i = cellof[j]
        for c in range(C):
            w, b = c >> 6, np.uint64(c & 63); n = 0
            for k in range(K - votes, K):
                n += int(((V[d + i * K + k, w] ^ ~Y[j, w]) >> b) & np.uint64(1))
            cnt[j, c] = n


@njit(cache=True, inline='always')
def case_loss(c, cnt, order, votes, sc, extra, ej):
    """loss of case c: the outputs of each part in order; after the first wrong one each counts log 2 (prefix).
    extra: changed counts for output ej (or -1)"""
    tot = 0.
    for pp in range(order.shape[0]):
        good = True
        for z in range(order.shape[1]):
            j = order[pp, z]
            if j < 0: break
            n = cnt[j, c] + (extra[j, c] if ej else 0)
            m = 2 * n - votes
            tot += math.log1p(math.exp(-m * sc)) if good else math.log(2.)
            good = good and m > 0
    return tot


@njit(cache=True)
def total(cnt, order, votes, sc, C, base):
    e = 0.
    for c in range(C):
        base[c] = case_loss(c, cnt, order, votes, sc, cnt, False); e += base[c]
    return e


@njit(cache=True)
def readers_of(d, K, ad, pat, A, B, T, live, start, rd_):
    S = len(live); n = np.zeros(S + 1, np.int64)
    M = ad.shape[0]
    for i in range(M):
        p = pat[i]
        for k in range(K):
            g = d + i * K + k
            if not live[g]: continue
            q = NEEDS[T[p, k]]
            if q & 1: n[ad[i, A[p, k]] + 1] += 1
            if q & 2 and not (q & 1 and ad[i, B[p, k]] == ad[i, A[p, k]]): n[ad[i, B[p, k]] + 1] += 1
    for s in range(S): n[s + 1] += n[s]
    start[:] = n; fill = n[:-1].copy()
    for i in range(M):
        p = pat[i]
        for k in range(K):
            g = d + i * K + k
            if not live[g]: continue
            q = NEEDS[T[p, k]]
            if q & 1: rd_[fill[ad[i, A[p, k]]]] = g; fill[ad[i, A[p, k]]] += 1
            if q & 2 and not (q & 1 and ad[i, B[p, k]] == ad[i, A[p, k]]): rd_[fill[ad[i, B[p, k]]]] = g; fill[ad[i, B[p, k]]] += 1


@njit(parallel=True, cache=True)
def effects(d, K, ad, pat, A, B, T, V, vo, Y, mask, cnt, base, order, votes, sc, start, rd_, flips, q, Dv, moved, touched, dc, hit):
    """q[f, c]: loss drop if gate flips[f] gives 1 instead of 0 in case c (exact, one gate in one cell)"""
    W = V.shape[1]; C = q.shape[1]
    for f in prange(len(flips)):
        th = get_thread_id(); g0 = flips[f]; D = Dv[th]; mv = moved[th]; tc = touched[th]; nt = 0; DC = dc[th]; H = hit[th]
        heap = [g0]; heap.pop()
        for w in range(W): D[g0, w] = mask[w]
        mv[g0] = 1; tc[nt] = g0; nt += 1
        for z in range(start[g0], start[g0 + 1]):
            if mv[rd_[z]] == 0: mv[rd_[z]] = 2; tc[nt] = rd_[z]; nt += 1; heapq_push(heap, rd_[z])
        cur = g0; any_ = False
        while True:
            if cur >= d:
                i, k = (cur - d) // K, (cur - d) % K
                if mv[cur] == 1 and vo[i, k] >= 0:  # a vote changed: count deltas
                    j = vo[i, k]
                    for w in range(W):
                        x = D[cur, w]
                        if x == 0: continue
                        for b in range(64):
                            if (x >> np.uint64(b)) & np.uint64(1):
                                c = w * 64 + b
                                right = ((V[cur, w] ^ ~Y[j, w]) >> np.uint64(b)) & np.uint64(1)
                                DC[j, c] += -1 if right else 1
                                H[c] = True; any_ = True
            if len(heap) == 0: break
            cur = heapq_pop(heap)
            i, k = (cur - d) // K, (cur - d) % K; p = pat[i]
            a, b = ad[i, A[p, k]], ad[i, B[p, k]]; dif = np.uint64(0)
            for w in range(W):
                xa = V[a, w] ^ (D[a, w] if mv[a] == 1 else np.uint64(0))
                xb = V[b, w] ^ (D[b, w] if mv[b] == 1 else np.uint64(0))
                n = gate(T[p, k], xa, xb) ^ V[cur, w]; D[cur, w] = n; dif |= n
            if dif:
                mv[cur] = 1
                for z in range(start[cur], start[cur + 1]):
                    if mv[rd_[z]] == 0: mv[rd_[z]] = 2; tc[nt] = rd_[z]; nt += 1; heapq_push(heap, rd_[z])
            else:
                mv[cur] = 3
        for c in range(C): q[f, c] = 0.
        if any_:
            for c in range(C):
                if H[c]:
                    new = case_loss(c, cnt, order, votes, sc, DC, True)
                    one = int((V[g0, c >> 6] >> np.uint64(c & 63)) & np.uint64(1))
                    q[f, c] = (new - base[c]) if one else (base[c] - new)
                    H[c] = False
                    for j in range(DC.shape[0]): DC[j, c] = 0
        for z in range(nt): mv[tc[z]] = 0


@njit(cache=True, inline='always')
def heapq_push(h, x):
    h.append(x); i = len(h) - 1
    while i > 0:
        p = (i - 1) >> 1
        if h[p] <= h[i]: break
        h[p], h[i] = h[i], h[p]; i = p


@njit(cache=True, inline='always')
def heapq_pop(h):
    top = h[0]; last = h.pop()
    if len(h):
        h[0] = last; i = 0; n = len(h)
        while True:
            l, r, s = 2 * i + 1, 2 * i + 2, i
            if l < n and h[l] < h[s]: s = l
            if r < n and h[r] < h[s]: s = r
            if s == i: break
            h[s], h[i] = h[i], h[s]; i = s
    return top


@njit(cache=True, inline='always')
def sigbit(i, x, w, bb, me, nc, cand_s, fresh_s, ad, V):
    """bit of candidate x in cell i, case (w, bb): 0 the current wire, 1..nc a signal, then the fresh gates"""
    if x == 0: return int((V[me, w] >> bb) & np.uint64(1))
    if x <= nc: return int((V[ad[i, cand_s[x - 1]], w] >> bb) & np.uint64(1))
    f = x - 1 - nc
    return int((gate(fresh_s[f, 2], V[ad[i, fresh_s[f, 0]], w], V[ad[i, fresh_s[f, 1]], w]) >> bb) & np.uint64(1))


@njit(parallel=True, cache=True)
def propose(d, K, ad, A, B, T, V, slots, cells, cstart, q, cand, fresh, nf, h, noise, both, noise2, gain, wa, wb, table, fwin):
    """slot s = (p, k): instances cells[cstart[s]:cstart[s+1]] (rows of q). For each side the other wire stays and the
    new one is the current wire, one of the candidate signals, or one of the first nf[s] fresh gates (two-input gates
    not yet in the circuit); each with its best table. both > 0: also both wires at once, pairs of the `both` best of
    each side (at most one of them fresh). Writes the new wires (-1: the fresh gate fwin[s]) and table."""
    C = q.shape[1]; nc = cand.shape[1]
    for s in prange(len(slots)):
        p, k = slots[s, 0], slots[s, 1]; X = 1 + nc + nf[s]
        best = -1e30; gain[s] = 0.; wa[s] = A[p, k]; wb[s] = B[p, k]; table[s] = T[p, k]; fwin[s] = -1
        cur = 0.
        for r in range(cstart[s], cstart[s + 1]):
            i = cells[r]
            for c in range(C):
                v = q[r, c]
                if v == 0.: continue
                w, bb = c >> 6, np.uint64(c & 63)
                ia = int((V[ad[i, A[p, k]], w] >> bb) & np.uint64(1)); ib = int((V[ad[i, B[p, k]], w] >> bb) & np.uint64(1))
                cur += v * ((T[p, k] >> (ia + 2 * ib)) & 1)
        topx = np.full((2, max(both, 1)), -1, np.int64); topv = np.full((2, max(both, 1)), -1e30)
        for sd in range(2):
            S = np.zeros((X, 4))
            for r in range(cstart[s], cstart[s + 1]):
                i = cells[r]; o = ad[i, B[p, k]] if sd == 0 else ad[i, A[p, k]]; me = ad[i, A[p, k]] if sd == 0 else ad[i, B[p, k]]
                for c in range(C):
                    v = q[r, c]
                    if v == 0.: continue
                    w, bb = c >> 6, np.uint64(c & 63)
                    ob = int((V[o, w] >> bb) & np.uint64(1))
                    for x in range(X):
                        xb = sigbit(i, x, w, bb, me, nc, cand[s], fresh[s], ad, V)
                        S[x, (xb + 2 * ob) if sd == 0 else (ob + 2 * xb)] += v
            for x in range(X):
                t = 0; val = 0.
                for z in range(4):
                    if S[x, z] > 0: t |= 1 << z; val += S[x, z]
                g = val - cur
                if both > 0:  # keep the best of this side
                    m = 0
                    for z in range(1, both):
                        if topv[sd, z] < topv[sd, m]: m = z
                    if g > topv[sd, m]: topv[sd, m] = g; topx[sd, m] = x
                ng = g + h * noise[s, sd, x]
                if ng > best:
                    best = ng; gain[s] = ng; table[s] = t
                    code = -1 if x > nc else ((A[p, k] if sd == 0 else B[p, k]) if x == 0 else cand[s, x - 1])
                    fwin[s] = x - 1 - nc if x > nc else -1
                    if sd == 0: wa[s] = code; wb[s] = B[p, k]
                    else: wa[s] = A[p, k]; wb[s] = code
        for e0 in range(both):  # both wires at once
            x0 = topx[0, e0]
            if x0 < 0: continue
            for e1 in range(both):
                x1 = topx[1, e1]
                if x1 < 0 or (x0 > nc and x1 > nc): continue
                S2 = np.zeros(4)
                for r in range(cstart[s], cstart[s + 1]):
                    i = cells[r]; ma = ad[i, A[p, k]]; mb_ = ad[i, B[p, k]]
                    for c in range(C):
                        v = q[r, c]
                        if v == 0.: continue
                        w, bb = c >> 6, np.uint64(c & 63)
                        S2[sigbit(i, x0, w, bb, ma, nc, cand[s], fresh[s], ad, V) + 2 * sigbit(i, x1, w, bb, mb_, nc, cand[s], fresh[s], ad, V)] += v
                t = 0; val = 0.
                for z in range(4):
                    if S2[z] > 0: t |= 1 << z; val += S2[z]
                ng = val - cur + h * noise2[s, e0, e1]
                if ng > best:
                    best = ng; gain[s] = ng; table[s] = t
                    wa[s] = -1 if x0 > nc else (A[p, k] if x0 == 0 else cand[s, x0 - 1])
                    wb[s] = -1 if x1 > nc else (B[p, k] if x1 == 0 else cand[s, x1 - 1])
                    fwin[s] = x0 - 1 - nc if x0 > nc else (x1 - 1 - nc if x1 > nc else -1)


XOR_LIKE, AND_LIKE = np.array([6, 9]), np.array([1, 2, 4, 7, 8, 11, 13, 14])


class Wide:
    """The data of some layouts side by side (repeat_exchange.Set) and a circuit of P patterns"""
    def __init__(s, name, parts, K, votes, pat=None, sharp=1.):
        st = rx.Set(name, parts, K, votes, 1)
        s.name, s.K, s.votes, s.ad, s.vo, s.codes = name, K, votes, st.ad, st.vo, st.codes
        s.M = len(s.ad); s.d = 1 + s.M * st.U; s.C = st.C; s.X, s.Y = st.X, st.Y
        s.own = s.codes - K; s.nin = st.base  # codes below nin are inputs
        s.inputs = .5
        s.pat = np.zeros(s.M, np.int64) if pat is None else pat
        s.S = s.d + s.M * K; s.W = (s.C + 63) // 64
        s.V = np.zeros((s.S, s.W), np.uint64); s.V[:s.d] = pack(s.X)
        s.PY = pack(s.Y); s.mask = pack(np.ones((1, s.C), np.uint8))[0]
        J = len(s.Y); s.cellof = np.zeros(J, np.int64)
        for i in range(s.M):
            if s.vo[i, K - 1] >= 0: s.cellof[s.vo[i, K - 1]] = i
        # outputs of each part in the order of their cells
        parts_of, at = [], 0
        for n, X, Y in parts:
            parts_of.append(list(range(at, at + len(Y)))); at += len(Y)
        mx = max(len(o) for o in parts_of)
        s.order = np.full((len(parts_of), mx), -1, np.int64)
        for z, o in enumerate(parts_of):
            o = sorted(o, key=lambda j: s.cellof[j]); s.order[z, :len(o)] = o
        s.sc = sharp / votes ** .5
        s.cnt = np.zeros((J, s.C), np.int64); s.base = np.zeros(s.C)
    def draw(s, rng, lim):
        """wires below lim (array): a share `inputs` from the inputs, the rest from all signals"""
        lim = np.asarray(lim); x = rng.integers(0, lim)
        return np.where(rng.random(lim.shape) < s.inputs, rng.integers(0, s.nin, lim.shape), x).astype(np.int64)
    def random(s, rng, P=1):
        lim = np.broadcast_to(s.own + np.arange(s.K), (P, s.K))
        return [s.draw(rng, lim), s.draw(rng, lim), rng.integers(1, 15, (P, s.K)).astype(np.int64)]
    def loss(s, c):
        forward(s.d, s.K, s.ad, s.pat, *c, s.V); counts(s.d, s.K, s.V, s.vo, s.cellof, s.votes, s.PY, s.C, s.cnt)
        return total(s.cnt, s.order, s.votes, s.sc, s.C, s.base)
    def wrong(s, c):
        """share of cases with some output wrong, share of output bits wrong"""
        s.loss(c); ok = 2 * s.cnt - s.votes > 0
        return float(1 - ok.all(0).mean()), float(1 - ok.mean())
    def live(s, c):
        lv = np.zeros(s.S, bool); liveness(s.d, s.K, s.ad, s.pat, *c, s.vo, lv); return lv
    def used(s, c):
        lv = s.live(c)[s.d:].reshape(s.M, s.K); P = c[0].shape[0]
        u = np.zeros((P, s.K), bool)
        for p in range(P): u[p] = lv[s.pat == p].any(0)
        return u
    def flips(s, c, flips_):
        """exact flip effects of the given flat gates; s.base and s.cnt must be current"""
        n = get_num_threads(); lv = s.live(c); start = np.zeros(s.S + 1, np.int64); rd_ = np.zeros(2 * s.S + 1, np.int64)
        readers_of(s.d, s.K, s.ad, s.pat, *c, lv, start, rd_)
        if not hasattr(s, 'buf'):
            s.buf = (np.zeros((n, s.S, s.W), np.uint64), np.zeros((n, s.S), np.uint8), np.zeros((n, s.S), np.int64), np.zeros((n, len(s.Y), s.C), np.int64), np.zeros((n, s.C), np.bool_))
        q = np.zeros((len(flips_), s.C), np.float32)
        effects(s.d, s.K, s.ad, s.pat, *c, s.V, s.vo, s.PY, s.mask, s.cnt, s.base, s.order, s.votes, s.sc, start, rd_, np.asarray(flips_, np.int64), q, *s.buf)
        return q, lv


def step(s, c, rng, pick, wires, h, ratio, single, fresh=0, both=0, unit=0., cap=0):
    """one step; returns (loss after, changes kept). fresh: so many fresh gates per slot as candidates (written into
    an unused slot below it when one wins); both: pairs of the `both` best wires of each side.
    unit: price of a used slot; changes are judged by loss + unit * used slots. cap > 0: every used slot over cap
    costs 1000 (so a circuit over the cap only shrinks)"""
    def E():
        e = s.loss(c)
        if unit or cap:
            u = int(s.used(c).sum()); e += unit * u + (1e3 * max(0, u - cap) if cap else 0.)
        return e
    P = c[0].shape[0]
    lv = s.live(c); use = lv[s.d:].reshape(s.M, s.K)
    up = np.zeros((P, s.K), bool)
    for p in range(P): up[p] = use[s.pat == p].any(0)
    for p in range(P):  # free trial structure in the slots nobody uses
        dead = np.flatnonzero(~up[p]); lim = s.own + dead
        c[0][p, dead], c[1][p, dead], c[2][p, dead] = s.draw(rng, lim), s.draw(rng, lim), rng.integers(1, 15, len(dead))
    before = E(); s.loss(c)
    cand_slots = np.argwhere(up)
    if not len(cand_slots): return before, 0
    sl = cand_slots[rng.choice(len(cand_slots), min(pick, len(cand_slots)), replace=False)]
    cells, cs = [], [0]
    for p, k in sl:
        cc = np.flatnonzero(use[:, k] & (s.pat == p)); cells.append(cc); cs.append(cs[-1] + len(cc))
    cells = np.concatenate(cells).astype(np.int64); cs = np.array(cs, np.int64)
    flat = s.d + cells * s.K + np.repeat(sl[:, 1], np.diff(cs))
    q, _ = s.flips(c, flat)
    n = len(sl)
    cand = s.draw(rng, np.broadcast_to(s.own + sl[:, 1][:, None], (n, wires)))
    # fresh gates: each picked slot gets its own unused slot j below it, and fresh gates that slot j could hold
    D = max(fresh, 1); fr = np.zeros((n, D, 3), np.int64); nf = np.zeros(n, np.int64); fj = np.full(n, -1)
    if fresh:
        free = {p: list(rng.permutation(np.flatnonzero(~up[p]))) for p in set(sl[:, 0].tolist())}
        for z, (p, k) in enumerate(sl):
            js = [j for j in free[p] if j < k]
            if not js: continue
            j = js[0]; free[p].remove(j); fj[z] = j; nf[z] = fresh
            fr[z, :, 0], fr[z, :, 1] = s.draw(rng, np.full(fresh, s.own + j)), s.draw(rng, np.full(fresh, s.own + j))
            fr[z, :, 2] = np.where(rng.random(fresh) < .5, rng.choice(XOR_LIKE, fresh), rng.choice(AND_LIKE, fresh))
    X = 1 + wires + D
    noise = -np.log(-np.log(rng.random((n, 2, X)))); noise2 = -np.log(-np.log(rng.random((n, max(both, 1), max(both, 1)))))
    gain, wa, wb, table, fwin = np.zeros(n), np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    propose(s.d, s.K, s.ad, *c, s.V, sl.astype(np.int64), cells, cs, q, cand, fr, nf, h, noise, both, noise2, gain, wa, wb, table, fwin)
    order = np.argsort(-gain); order = order[gain[order] > 0][:max(1, int(ratio * n + .5))]
    old = [w.copy() for w in c]
    s.made = getattr(s, 'made', np.zeros(3, np.int64))

    def apply(idx):
        for z in idx:
            p, k = sl[z]; a, b = wa[z], wb[z]
            if fwin[z] >= 0:
                j = fj[z]; c[0][p, j], c[1][p, j], c[2][p, j] = fr[z, fwin[z]]
                a, b = (s.own + j if a < 0 else a), (s.own + j if b < 0 else b)
            c[0][p, k], c[1][p, k], c[2][p, k] = a, b, table[z]

    def count(idx):  # kinds of changes kept: with a fresh gate, both wires new, other
        for z in idx:
            p, k = sl[z]
            s.made[0 if fwin[z] >= 0 else 1 if (wa[z] != old[0][p, k] and wb[z] != old[1][p, k]) else 2] += 1
    few = list(order)
    while few:
        apply(few); now = E()
        if now <= before + h: count(few); return now, len(few)
        for w, o in zip(c, old): w[:] = o
        few = few[:len(few) // 2] if not single else []
    kept = 0
    if single:
        for z in order:
            apply([z]); now = E()
            if now <= before + h: count([z]); before, kept = now, kept + 1; old = [w.copy() for w in c]
            else:
                for w, o in zip(c, old): w[:] = o
    return E(), kept


def check():
    """loss, wrong numbers and flip effects against a plain evaluation in numpy"""
    rng = np.random.default_rng(0)
    for name, n, K, votes, P in (('root(a)', 3, 20, 5, 1), ('root(a)', 2, 40, 7, 1), ('a + b + c', 4, 16, 5, 1), ('a * b', 3, 18, 5, 1), ('root(a)', 3, 20, 5, 0)):
        parts = [(n, *rd.data(name, n, 100, rng))] + ([(n - 1, *rd.data(name, n - 1, 100, rng))] if name == 'root(a)' else [])
        s0 = Wide(name, parts, K, votes)
        pat = None if P else np.arange(s0.M, dtype=np.int64)
        s = Wide(name, parts, K, votes, pat); M = s.M; Pn = 1 if P else M
        def full(c, ov=None):
            V = list(s.X.astype(int)); S = np.zeros((len(s.Y), s.C), int)
            for i in range(M):
                p = s.pat[i]
                for k in range(K):
                    v = c[2][p, k] >> (V[s.ad[i, c[0][p, k]]] + 2 * V[s.ad[i, c[1][p, k]]]) & 1
                    if ov and ov[:2] == (i, k): v = np.full(s.C, ov[2])
                    V.append(v)
                    if s.vo[i, k] >= 0: S[s.vo[i, k]] += 2 * (v == s.Y[s.vo[i, k]]) - 1
            l = np.zeros(s.C); bad = np.zeros(s.C, bool)
            for row in s.order:
                good = np.ones(s.C, bool)
                for j in row[row >= 0]:
                    l += np.where(good, np.log1p(np.exp(-S[j] * s.sc)), np.log(2)); good &= S[j] > 0
                bad |= ~good
            return l, bad.mean()
        for rep in range(6):
            c = s.random(rng, Pn)
            if rep % 2:
                for _ in range(3): step(s, c, rng, 8, 16, .5, .5, rep % 4 == 1, 4 * (rep % 3 > 0), 3 * (rep % 3 == 2))
            l, bad = full(c); e = s.loss(c); assert abs(e - l.sum()) < 1e-6 * max(1, abs(e)), (e, l.sum()); assert abs(s.wrong(c)[0] - bad) < 1e-9
            lv = s.live(c); gs = np.flatnonzero(lv[s.d:])
            pick = rng.choice(gs, min(12, len(gs)), replace=False); s.loss(c); q, _ = s.flips(c, s.d + pick)
            for z, g in enumerate(pick):
                i, k = divmod(int(g), K); r = full(c, (i, k, 0))[0] - full(c, (i, k, 1))[0]
                assert np.abs(q[z] - r).max() < 1e-4, (name, rep, np.abs(q[z] - r).max())
        print(name, 'K', K, 'votes', votes, 'shared' if P else 'own gates per cell', ': loss, wrong and flip effects agree with plain evaluation', flush=True)


if __name__ == '__main__' and sys.argv[1] == 'check':
    check()
