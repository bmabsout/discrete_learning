"""
Learners of walker tables, all judged by the same exact score (core.cost + core.fixed).
exact_search: every table in order of price. learner: proposals (averaging over walks, or random changes), then exact changes of single rows, and a trial per added bit.
"""
import itertools, math, time
import numpy as np
from numba import njit
import core as C, climb as K
S = C.S


@njit(cache=True)
def look(A, X, O, Y, ny, sd, lost, zone, wait, use, seen, pic, tick):
    """
    Runs all walks of a partly decided table. wait[h, r, 0]: walkers waiting for the move there, [.., 1]: for the new state, [.., 2]: for the colour. use: rows visited. ny: drawn cells per pair, sd: seeds (-1: none), lost and zone: see unreached.
    Returns: wrong cells no completion can mend, wrong cells if every waiting walk ended here (-1: that is not a table), walkers waiting
    """
    wait[:] = 0; use[:] = 0; sure = now = nw = 0; table = True
    for p in range(len(X)):
        x, y, o = X[p], Y[p], O[p]; open_ = False; part = out = 0; w = ny[p]; tick[0] += 1; tp = tick[0] * 8
        for s in sd[p]:
            if s < 0: break
            tick[1] += 1; k = tick[1]; c, h = s, 0
            while seen[c, h] != k:
                seen[c, h] = k; r = o[c]; use[h, r] = 1
                if x[c] == 0 and pic[c] < tp:
                    z = A[h, r, 0]; pic[c] = tp
                    if z < 0:
                        wait[h, r, 2] += 1; nw += 1; w += 1 if y[c] == 0 else -1 if y[c] == 3 else 0; open_ = True
                        if A[h, r, 1] >= 0: table = False
                        if y[c] == 0: part += 1; out += 1 - zone[p, c]
                        break
                    if y[c] == 0: part += 1; out += 1 - zone[p, c]; w += 1
                    elif y[c] == 3 + z: w -= 1
                    elif not open_: part += 1; out += 1 - zone[p, c]  # a walker before it that still waits might draw the other colour first
                m = A[h, r, 1]
                if m < 0: wait[h, r, 0] += 1; nw += 1; open_ = True; break
                if m == 4 or x[c + C.STEP[m]] == 1: break
                if A[h, r, 2] < 0: wait[h, r, 1] += 1; nw += 1; open_ = True; table = False; break
                c += C.STEP[m]; h = A[h, r, 2]
        now += w; sure += max(part, out + lost[p]) if open_ else w
    return sure, now if table else -1, nw


@njit(cache=True)
def deepen(A, X, O, Y, ny, sd, lost, zone, N, row, top, B, keep, st, cap, seen, pic, tick, wide):
    """depth first below a partly decided table, dropping it when its price so far is over B[0]. st: [nodes, node limit, tables kept]. keep: the best tables, B[1] their price. cap: most wrong cells. wide: rows compared before one is chosen"""
    st[0] += 1
    if st[0] > st[1]: return
    H = len(A); wait = np.zeros((H, 16, 3), np.int64); use = np.zeros((H, 16), np.int64); sure, now, nw = look(A, X, O, Y, ny, sd, lost, zone, wait, use, seen, pic, tick); u = use.sum()
    if sure > cap or C.errcode(sure, N) + row * u > B[0] + 1e-9: return
    v = C.errcode(now, N) + row * u if now >= 0 else 1e18  # as it stands, every open row a stop
    if B[2] > 0:
        if nw == 0:
            if st[2] < len(keep): keep[st[2]] = A
            st[2] += 1
    elif now >= 0 and now <= cap and v < B[1] + 1e-9:
        if v < B[1] - 1e-9: B[1] = v; st[2] = 0; B[0] = min(B[0], v)
        if nw == 0 or st[2] == 0:
            if st[2] < len(keep): keep[st[2]] = A
            st[2] += 1
    if nw == 0: return
    w2 = np.zeros((H, 16, 3), np.int64); u2 = np.zeros((H, 16), np.int64); bh, br, bq, few = -1, -1, -1, 1e9; good = np.zeros(8, np.bool_); g2 = np.zeros(8, np.bool_)
    for a in range(wide):
        b = 0; h, r, q = 0, 0, 0
        for i in range(H):
            for j in range(16):
                for l in range(3):
                    if wait[i, j, l] > b: b = wait[i, j, l]; h, r, q = i, j, l
        if b == 0: break
        wait[h, r, q] = 0; f = 1 if q == 2 else 3 - q if q == 0 else 2; f = 0 if q == 2 else 1 if q == 0 else 2; n = 0
        for z in range(2 if q == 2 else 5 if q == 0 else min(H, top + 2)):
            A[h, r, f] = z; sure, _, _ = look(A, X, O, Y, ny, sd, lost, zone, w2, u2, seen, pic, tick); st[0] += 1; g2[z] = sure <= cap and C.errcode(sure, N) + row * u2.sum() <= B[0] + 1e-9; n += g2[z]
        A[h, r, f] = -1
        if n < few: few = n; bh, br, bq = h, r, f; good[:] = g2
        if n == 0: return
        if n == 1: break
    for z in range(2 if bq == 0 else 5 if bq == 1 else min(H, top + 2)):
        if good[z]: A[bh, br, bq] = z; deepen(A, X, O, Y, ny, sd, lost, zone, N, row, max(top, z) if bq == 2 else top, B, keep, st, cap, seen, pic, tick, wide)
    A[bh, br, bq] = -1


def unreached(X, Y):
    """
    A patch of drawn cells which touches no seed costs a wrong cell, in it (not drawn) or beside it (a walker came through an empty cell). Patches whose cells and neighbours do not overlap cost one each.
    lost: number of such patches per pair (chosen one after the other, small ones first), zone: their cells and neighbours; wrong cells elsewhere come on top
    """
    lost, zone = np.zeros(len(X), np.int64), np.zeros(X.shape, np.int64)
    for p, (x, y) in enumerate(zip(X, Y)):
        seen = set(); patches = []
        for c in np.nonzero(y > 2)[0]:
            if c in seen: continue
            q, near, seed = [int(c)], set(), False; seen.add(int(c))
            for a in q:
                near.add(a)
                for d in C.STEP[:4]:
                    b = int(a + d); seed |= x[b] == 2
                    if x[b] == 0: near.add(b)
                    if y[b] > 2 and b not in seen: seen.add(b); q.append(b)
            if not seed: patches.append(near)
        for near in sorted(patches, key=len):
            if not any(zone[p, a] for a in near): lost[p] += 1; zone[p, list(near)] = 1
    return lost, zone


def below(H, X, O, Y, N, row, B, keep, st, cap, wide=3, un=None):
    sd = np.full((len(X), 8), -1)
    for p, x in enumerate(X): z = np.nonzero(x == 2)[0]; sd[p, :len(z)] = z
    deepen(np.full((H, 16, 3), -1), X, O, Y, (Y > 2).sum(1), sd, *(un or unreached(X, Y)), N, row, 0, B, keep, st, cap, np.zeros((S * S, H), np.int64), np.zeros(S * S, np.int64), np.zeros(2, np.int64), wide)


def exact_search(X, Y, seconds, states=(1, 2, 4, 8), cap=10 ** 6, step=5., kept=64, wide=3, spread=3.):
    """raises the allowed price step by step; in each round all reading sets and state numbers. Returns the best table, all equally good ones found, whether it is proved best"""
    end = time.time() + seconds; N = C.ncells(X); Os = [C.readings(X, m) for m in range(16)]; best = (1e18, None, 0); ties = []; un = unreached(X, Y); lim = C.errcode(int(un[0].sum()), N) + C.fixed(1) + 1; proved = False; nodes = 0; rate = 2e5
    while True:
        cut = False; new = []
        for H in states:
            for mask in range(16):
                left = end - time.time()
                if left <= 0: cut = True; break
                f = C.fixed(H); top = min(lim, best[0]) - f; B = np.array([top, best[0] - f, 0.]); st = np.array([0, int(max(1000, left * rate)), 0]); keep = np.full((kept, H, 16, 3), -1); t = time.time()
                below(H, X, Os[mask], Y, N, C.rowprice(H), B, keep, st, cap, wide, un); nodes += st[0]; dt = time.time() - t
                if dt > .05: rate = st[0] / dt
                if st[0] > st[1]: cut = True
                if st[2]:
                    if B[1] + f < best[0] - 1e-9: ties = []
                    best = (min(best[0], B[1] + f), 0, 0); ties = [a for a in ties if not (len(a[0]) == H and a[1] == mask)] + [(np.array(t), mask) for t in keep[:min(st[2], kept)]]
            if cut: break
        if cut: break
        if best[0] <= lim: proved = True; break  # everything cheaper was looked at
        lim += step
    if not ties: A = np.zeros((1, 16, 3), int); A[..., 1] = 4; best = (K.total(A, X, Y, 0), 0, 0); ties = [(A, 0)]  # nothing found: every walk stops at once
    r = dict(net=K.nothing(X, Y) - best[0], cost=best[0], A=ties[0][0], mask=ties[0][1], proved=proved, nodes=nodes)
    pool = [(best[0], a, m) for a, m in ties]
    if proved and spread:  # all tables at most spread nats dearer than the best
        full = []; whole = True
        for H in states:
            for mask in range(16):
                left = end + .25 * seconds - time.time(); f = C.fixed(H); B = np.array([best[0] + spread - f, 0., 1.]); st = np.array([0, int(max(1000, left * rate)), 0]); keep = np.full((3000, H, 16, 3), -1)
                if B[0] < 0 or not whole: continue
                below(H, X, Os[mask], Y, N, C.rowprice(H), B, keep, st, cap, wide, un); whole &= st[0] <= st[1] and st[2] <= len(keep)
                full += [(C.cost(np.where(t[..., :1] * 0 + np.arange(3) == 2, np.maximum(t, 0), t), X, Os[mask], Y, N, C.rowprice(H))[0] + f, t.copy(), mask) for t in keep[:min(st[2], len(keep))]]
        if len(full) >= len(pool): pool = full
        r['whole'] = whole
    return dict(r, pool=pool, sec=seconds - (end - time.time()))


def vote(pool, X, Z, limit=600):
    """every table draws the fresh grids; each has the weight exp(-price) times the number of ways to fill the entries X leaves open; the heaviest picture wins. Returns the pictures and the share of weight behind them"""
    low = min(c for c, _, _ in pool); w, P = [], []
    for c, A, mask in sorted(pool, key=lambda t: t[0])[:limit]:
        used = C.draws(A, X, C.readings(X, mask))[1] > 0; w.append(math.exp(low - c) * 2. ** (A[used][:, 0] < 0).sum() * float(len(A)) ** ((A[used][:, 2] < 0) & (A[used][:, 1] >= 0)).sum()); P.append(answers(filled(A, mask, X), mask, Z))
    out, sure = np.zeros_like(Z), np.zeros(len(Z)); w = np.array(w)
    for i in range(len(Z)):
        d = {}
        for a, p in zip(w, P): k = p[i].tobytes(); d[k] = d.get(k, 0) + a
        k = max(d, key=d.get); out[i] = np.frombuffer(k, P[0].dtype); sure[i] = d[k] / w.sum()
    return out, sure


@njit(cache=True)
def em(W, M, X, O, Y, r, slack, iters, sharp):
    """expected counts, iters times; the counts are raised to the power sharp of the round, so that the rates move towards 0 and 1"""
    L = 0.
    for t in range(iters):
        cw, cm = np.full(W.shape, .02), np.full(M.shape, .02 / M.shape[2]); L = C.fb(X, O, Y, W, M, r, slack, cw, cm)
        for i in range(len(W)):
            W[i] = cw[i] / cw[i].sum(); M[i] = cm[i] / cm[i].sum()
            if sharp != 1.: W[i] = W[i] ** sharp / (W[i] ** sharp).sum(); M[i] = M[i] ** sharp / (M[i] ** sharp).sum()
    return L


@njit(cache=True)
def harden(W, M, H):
    A = np.zeros((H, 16, 3), np.int64)
    for h in range(H):
        for r in range(16): R = h * 16 + r; j = M[R].argmax(); A[h, r, 0] = W[R].argmax(); A[h, r, 1] = j // H; A[h, r, 2] = j % H
    return A


def soften(A, q, rng, noise):
    H = len(A); W = np.full((16 * H, 2), 1 - q); M = np.full((16 * H, 5, H), (1 - q) / (5 * H - 1)); R = np.arange(16 * H); F = A.reshape(-1, 3); W[R, F[:, 0]] = q; M[R, F[:, 1], F[:, 2]] = q
    W = W * rng.gamma(noise, 1, W.shape) + 1e-9; M = M * rng.gamma(noise, 1, M.shape) + 1e-9; return W / W.sum(1, keepdims=True), M / M.sum((1, 2), keepdims=True)


def plain(A, X, O):
    """one key for tables that differ only in unused rows or in the names of the states"""
    used = C.draws(A, X, O)[1] > 0; H = len(A); keys = []
    for q in itertools.permutations(range(1, H)) if H <= 4 else [range(1, H)]:
        q = np.array([0, *q]); B = np.full_like(A, -1); B[q] = np.where(used[..., None], np.stack([A[..., 0], A[..., 1], q[A[..., 2]]], -1), -1); keys.append(B.astype(np.int8).tobytes())
    return min(keys)


def learner(X, Y, seconds, seed, averaging=True, states=None, price=True, r=.02, slack=2, iters=12, sharp=1.3, q=.7, noise=1., kick=.35, trials=3, repairs=3, most=8, spread=3.):
    """
    start: 0 bits (or states[0]), random table -> proposal -> exact row changes. repairs: new proposals from the present table, kept if better. trials: each tries one more bit, kept if the total falls.
    averaging=False: the proposal is the start with a share kick of its rows drawn anew
    """
    end = time.time() + seconds; rng = np.random.default_rng([seed, 5]); K.seed(seed); N = C.ncells(X); Os = [C.readings(X, m) for m in range(16)]; best = (1e18, None, 0); starts = 0; first = states or 1
    def propose(A, mask, fresh):
        H = len(A)
        if averaging:
            if fresh: W, M = rng.dirichlet([1.] * 2, 16 * H) + 1e-9, (rng.dirichlet([1.] * (5 * H), 16 * H) + 1e-9).reshape(-1, 5, H)
            else: W, M = soften(A, q, rng, noise)
            em(W, M, X, Os[mask], Y, r, slack, iters, sharp); B = harden(W, M, H)
        else:
            B = A.copy(); z = rng.random((H, 16)) < (1 if fresh else kick); B[z] = np.stack([rng.integers(2, size=(H, 16)), rng.integers(5, size=(H, 16)), rng.integers(H, size=(H, 16))], -1)[z]
        c = K.climb(B, X, Os[mask], Y, N, C.rowprice(H) if price else 0., 30)[0] + (C.fixed(H) if price else 0.)
        if c < best[0] + spread and len(pool) < 20000: pool.setdefault(plain(B, X, Os[mask]) + bytes([mask]), (c, B, mask))
        return c, B
    pool = {}; good = np.full(16, 1e18)
    while time.time() < end:
        # reading sets take turns; later the ones that did well more often
        mask = starts % 16 if starts < 32 or rng.random() < .3 else int(rng.choice(np.argsort(good)[:4])); starts += 1
        c, A = propose(np.zeros((first, 16, 3), np.int64), mask, True)
        if best[1] is not None and rng.random() < .3 and best[2] == mask: c, A = best[0], best[1].copy()
        t = 0
        while t < repairs + trials and time.time() < end:
            if t < repairs: d, B = propose(A, mask, False)
            else:
                if states or len(A) >= most: break
                d, B = propose(np.concatenate([A, A]), mask, False)
            if d < c - 1e-9: c, A, t = d, B, 0
            else: t += 1
        good[mask] = min(good[mask], c)
        if c < best[0] - 1e-9: best = (c, A.copy(), mask)
    return dict(net=K.nothing(X, Y) - best[0], cost=best[0], A=best[1], mask=best[2], starts=starts, pool=[v for v in pool.values() if v[0] <= best[0] + spread])


def answers(A, mask, Z): return C.draws(A, Z, C.readings(Z, mask))[0]


def spoil(Y, X, share, seed):
    """wrong cells in the training outputs: every cell that is neither wall nor seed, with probability share, gets one of the two other values"""
    if not share: return Y
    g = np.random.default_rng([seed, 99, int(share * 1000)]); Y = Y.copy(); z = (X == 0) & (g.random(Y.shape) < share); v = np.array([0, 3, 4]); i = np.searchsorted(v, Y[z]); Y[z] = v[(i + g.integers(1, 3, z.sum())) % 3]; return Y


def filled(A, mask, X):
    """rows never used on X (or left open) take the values of the used row of the same state whose readings differ least; an open new state stays the same state"""
    A = A.copy(); used = C.draws(A, X, C.readings(X, mask))[1] > 0
    for h in range(len(A)):
        A[h, :, 2] = np.where(A[h, :, 2] < 0, h, A[h, :, 2]); col = A[h, used[h] & (A[h, :, 0] >= 0), 0]; w = int(round(col.mean())) if len(col) else 0; A[h, :, 0] = np.where(A[h, :, 0] < 0, w, A[h, :, 0])
        have = [r for r in range(16) if used[h, r] and A[h, r, 1] >= 0]
        for r in range(16):
            if not used[h, r] or A[h, r, 1] < 0: A[h, r] = A[h, min(have, key=lambda q: (bin((q ^ r) & mask).count('1'), q))] if have else (0, 4, h)
    return A
