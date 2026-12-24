"""
Round 7: grow what is demanded. A move for wide_descent.py (shared pattern, P = 1) that builds a MODULE of up
to 3 new gates for a used slot k, from the exact flip effects q of k (q[r, c] > 0: in instance r, case c the loss
wants k = 1).

  The change wanted: k's old function moves to a free slot j0 below k, and k becomes a reader f(old, s) of a new
  bit s: k keeps its function except where s says otherwise. The gain of s under a reader table f is exact to
  first order: sum over instances and cases of q * (f(o, s) - o), o the old output of k.
  s is a small tree of new gates, built greedily with a beam over every signal the cell can see: inputs, the used
  gates of the neighbour cells, own used slots below the module, and (only as a direct input of the top gate) the
  module's own top in a neighbour cell: a state bit, read across the cell border. Its value depends on itself;
  cells are scanned in order (a cell's neighbours come before it), as the circuit itself is computed.
    size 1: s = t(x, y); size 2: s = t(g, z), g of size 1; size 3: s = t(g1, g2).
  The whole module is then judged by a real evaluation (the step's energy) and kept or taken back at once.
  mode 'random': the same, but leaves, tables and reader drawn at random (the control).
"""
import numpy as np

TABLES = [t for t in range(1, 15)]  # non-constant tables of two inputs


def tab(t, x, y):
    """table t on bool arrays (index x + 2 y)"""
    r = np.zeros(np.broadcast(x, y).shape, bool)
    for i in range(4):
        if t >> i & 1: r |= (x == (i & 1)) & (y == (i >> 1))
    return r


class Ctx:
    """values of the visible signals of slot k for every cell, from the current circuit (s.V must be current)"""
    def __init__(s, w, c, k, used, slots):
        bits = np.unpackbits(w.V.view(np.uint8), axis=1, bitorder='little')[:, :w.C].astype(bool)
        s.w, s.k, s.bits = w, k, bits
        K, own, nin = w.K, w.own, w.nin; s.blocks = (own - nin) // K
        lo = min(slots)
        # slots whose value can change when k changes (k and everything reading it, in this cell or across cells)
        aff = {k}; codes_of = lambda a: {own + a} | {nin + b * K + a for b in range(s.blocks)}
        while True:
            bad = set().union(*(codes_of(a) for a in aff)); new = {j for j in range(K) if used[j] and (int(c[0][0, j]) in bad or int(c[1][0, j]) in bad)} - aff
            if not new: break
            aff |= new
        s.aff = aff
        s.leaves = list(range(1, nin)) + [nin + b * K + j for b in range(s.blocks) for j in range(K) if used[j] and j not in aff] + [own + j for j in range(lo) if used[j] and j not in aff]
        s.val = {x: bits[w.ad[:, x]] for x in s.leaves}  # (cells, cases)
        # neighbour b of cell i, for the state bit: the cell whose slot j the code nin + b K + j reads (-1: none)
        s.nb = np.full((s.blocks, w.M), -1)
        for b in range(s.blocks):
            g = w.ad[:, nin + b * K]
            s.nb[b] = np.where(g >= w.d, (g - w.d) // K, -1)

    def rec(s, t, xv, b):
        """s_i = t(x_i, s_nb(i)) for all cells in order (a missing neighbour gives 0)"""
        out = np.zeros_like(xv)
        for i in range(s.w.M):
            prev = s.nb[b, i]
            out[i] = tab(t, xv[i], out[prev] if prev >= 0 else np.zeros(xv.shape[1], bool))
        return out


def reader_gains(q, o):
    """returns gain(sv): the best reader table f(o, s) that reads s, from the four sums of q by (o, s)"""
    q0, q1 = (q * ~o).ravel(), (q * o).ravel(); S0, S1 = q0.sum(), q1.sum()
    fs = [f for f in TABLES if not all(((f >> (oo + 0)) & 1) == ((f >> (oo + 2)) & 1) for oo in (0, 1))]
    def gain(sv):
        v = sv.ravel().astype(np.float32); a01, a11 = float(q0 @ v), float(q1 @ v); a00, a10 = S0 - a01, S1 - a11
        Q = {(0, 0): a00, (1, 0): a10, (0, 1): a01, (1, 1): a11}
        best = (-np.inf, 0)
        for f in fs:  # gain = sum q (f(o, s) - o); index o + 2 s
            g = sum(Q[oo, ss] * (((f >> (oo + 2 * ss)) & 1) - oo) for oo in (0, 1) for ss in (0, 1))
            if g > best[0]: best = (g, f)
        return best
    return gain


def module_move(w, c, rng, k, q, rows, used, mode='demand', beam=12, maxg=3, ctx_stats=None):
    """propose a module for slot k (q: (len(rows), C) flip effects of k in cells `rows`). Returns a list of
    (slot, A, B, T) writes and the size, or None"""
    K, own = w.K, w.own
    free = [j for j in range(k) if not used[j]]
    # j0 (the old function) must sit above k's own inputs; tree gates below j0
    need = max([x - own for x in (c[0][0, k], c[1][0, k]) if x >= own] + [-1])
    hi = [j for j in free if j > need]
    if not hi or len(free) < maxg + 1: return None
    j0 = hi[-1]; tree = [j for j in free if j < j0][-maxg:]
    if len(tree) < maxg: return None
    ctx = Ctx(w, c, k, used, tree)
    o = ctx.bits[w.d + rows * K + k]  # old output of k in its instances
    rg = reader_gains(q, o); gain = lambda sv: rg(sv[rows])
    top = tree[-1]
    if mode == 'random':
        size = int(rng.integers(1, maxg + 1)); L = ctx.leaves; pick = lambda: L[int(rng.integers(len(L)))]
        t = lambda: TABLES[int(rng.integers(len(TABLES)))]
        b_rec = int(rng.integers(ctx.blocks))
        if size == 1:
            x = pick(); tt = t()
            if rng.random() < .5: sv = ctx.rec(tt, ctx.val[x], b_rec); spec = ('rec1', tt, x, b_rec)
            else: y = pick(); sv = tab(tt, ctx.val[x], ctx.val[y]); spec = ('g1', tt, x, y)
        elif size == 2:
            t1, x, y, tt, z = t(), pick(), pick(), t(), pick(); g = tab(t1, ctx.val[x], ctx.val[y])
            if rng.random() < .5: sv = ctx.rec(tt, g, b_rec); spec = ('rec2', tt, (t1, x, y), b_rec)
            else: sv = tab(tt, g, ctx.val[z]); spec = ('g2', tt, (t1, x, y), z)
        else:
            a1, b1 = (t(), pick(), pick()), (t(), pick(), pick()); tt = t()
            sv = tab(tt, tab(a1[0], ctx.val[a1[1]], ctx.val[a1[2]]), tab(b1[0], ctx.val[b1[1]], ctx.val[b1[2]])); spec = ('g3', tt, a1, b1)
        f = TABLES[int(rng.integers(len(TABLES)))]
        while all(((f >> oo) & 1) == ((f >> (oo + 2)) & 1) for oo in (0, 1)): f = TABLES[int(rng.integers(len(TABLES)))]
        g = float((q * (tab(f, o, sv[rows]).astype(np.float32) - o)).sum())
        cand = (g, f, spec)
    else:
        # leaves by their own gain as s
        sc = sorted(((gain(ctx.val[x])[0], x) for x in ctx.leaves), reverse=True)[:beam]
        B = [x for _, x in sc]; cands = []
        lev1 = []
        for i, x in enumerate(B):
            for y in B[i + 1:]:
                for tt in TABLES:
                    sv = tab(tt, ctx.val[x], ctx.val[y]); g, f = gain(sv); lev1.append((g, ('g1', tt, x, y), sv, f))
            for b in range(ctx.blocks):
                for tt in (1, 2, 4, 6, 7, 8, 9, 11, 13, 14):  # tables that read both inputs
                    sv = ctx.rec(tt, ctx.val[x], b); g, f = gain(sv); lev1.append((g, ('rec1', tt, x, b), sv, f))
        lev1.sort(key=lambda e: -e[0]); cands += [(g, f, spec) for g, spec, _, f in lev1[:beam]]
        if maxg >= 2:
            G = [e for e in lev1 if e[1][0] == 'g1'][:beam]; lev2 = []
            for g1, spec1, sv1, _ in G:
                for z in B:
                    for tt in TABLES:
                        sv = tab(tt, sv1, ctx.val[z]); g, f = gain(sv); lev2.append((g, ('g2', tt, spec1[1:], z), sv, f))
                for b in range(ctx.blocks):
                    for tt in (1, 2, 4, 6, 7, 8, 9, 11, 13, 14):
                        sv = ctx.rec(tt, sv1, b); g, f = gain(sv); lev2.append((g, ('rec2', tt, spec1[1:], b), sv, f))
            lev2.sort(key=lambda e: -e[0]); cands += [(g, f, spec) for g, spec, _, f in lev2[:beam]]
            if maxg >= 3:
                lev3 = []
                for i, (_, s1, v1, _) in enumerate(G):
                    for (_, s2, v2, _) in G[i + 1:]:
                        for tt in TABLES:
                            sv = tab(tt, v1, v2); g, f = gain(sv); lev3.append((g, ('g3', tt, s1[1:], s2[1:]), sv, f))
                lev3.sort(key=lambda e: -e[0]); cands += [(g, f, spec) for g, spec, _, f in lev3[:beam]]
        cands.sort(key=lambda e: -e[0])
        if not cands or cands[0][0] <= 0: return None
        cand = cands[0]
    g, f, spec = cand
    # writes: tree gates in `tree` (bottom up, top last), j0 = old function, k = f(j0, top)
    writes = []; kind = spec[0]
    if kind == 'g1': writes.append((top, spec[2], spec[3], spec[1])); size = 1
    elif kind == 'rec1':
        writes.append((top, spec[2], w.nin + spec[3] * K + top, spec[1])); size = 1
    elif kind in ('g2', 'rec2'):
        (t1, x, y) = spec[2]; lo = tree[-2]
        writes.append((lo, x, y, t1))
        writes.append((top, own + lo, spec[3] if kind == 'g2' else w.nin + spec[3] * K + top, spec[1])); size = 2
    else:
        (ta, xa, ya), (tb, xb, yb) = spec[2], spec[3]; l1, l2 = tree[-3], tree[-2]
        writes += [(l1, xa, ya, ta), (l2, xb, yb, tb), (top, own + l1, own + l2, spec[1])]; size = 3
    writes.append((j0, int(c[0][0, k]), int(c[1][0, k]), int(c[2][0, k])))
    writes.append((k, own + j0, own + top, f))
    return writes, size, g, spec


def predicted_top(w, c, k, used, writes, spec):
    """the module's top value in every cell, as module_move computes it (for the check)"""
    tree = sorted(j for j, *_ in writes[:-2])
    ctx = Ctx(w, c, k, used, tree)
    kind = spec[0]
    if kind == 'g1': return tab(spec[1], ctx.val[spec[2]], ctx.val[spec[3]])
    if kind == 'rec1': return ctx.rec(spec[1], ctx.val[spec[2]], spec[3])
    t1, x, y = spec[2]; g = tab(t1, ctx.val[x], ctx.val[y])
    if kind == 'g2': return tab(spec[1], g, ctx.val[spec[3]])
    if kind == 'rec2': return ctx.rec(spec[1], g, spec[3])
    (ta, xa, ya), (tb, xb, yb) = spec[2], spec[3]
    return tab(spec[1], tab(ta, ctx.val[xa], ctx.val[ya]), tab(tb, ctx.val[xb], ctx.val[yb]))


def try_module(w, c, rng, h, cap, mode, stats, beam=12, maxg=3):
    """one module proposal on a random used slot, judged at once by the real energy of the training batch
    (loss + 1000 per used slot over cap, as in wide_descent.step). stats: dict of counters by size."""
    def E():
        e = w.loss(c)
        if cap: e += 1e3 * max(0, int(w.used(c).sum()) - cap)
        return e
    before = E()
    lv = w.live(c); use = lv[w.d:].reshape(w.M, w.K); used = use.any(0)
    ks = np.flatnonzero(used)
    if not len(ks): return 0
    k = int(rng.choice(ks))
    d, k, nu = make_room(w, c, used, k)  # the same circuit, the free slots just below k
    for q_ in range(3): c[q_][:] = d[q_]
    lv = w.live(c); use = lv[w.d:].reshape(w.M, w.K); used = use.any(0)
    before = E(); rows = np.flatnonzero(use[:, k]).astype(np.int64)
    w.loss(c); q, _ = w.flips(c, w.d + rows * w.K + k)
    w.loss(c)  # V current again
    r = module_move(w, c, rng, k, q, rows, used, mode, beam, maxg)
    if r is None: return 0
    writes, size, g, spec = r
    stats.setdefault('proposed', [0] * (maxg + 1))[size] += 1
    old = [(j, int(c[0][0, j]), int(c[1][0, j]), int(c[2][0, j])) for j, *_ in writes]
    for j, a, b, t in writes: c[0][0, j], c[1][0, j], c[2][0, j] = a, b, t
    if E() <= before + h:
        stats.setdefault('accepted', [0] * (maxg + 1))[size] += 1
        stats.setdefault('modules', []).append((size, [(j, a, b, t) for j, a, b, t in writes[:-2]]))
        return 1
    for j, a, b, t in old: c[0][0, j], c[1][0, j], c[2][0, j] = a, b, t
    return 0


def alive(w, c, stats, maxg=3):
    """accepted modules whose gates are all still there and in use, by size"""
    used = w.used(c)[0]; n = [0] * (maxg + 1)
    for size, gates in stats.get('modules', []):
        if all(used[j] and (c[0][0, j], c[1][0, j], c[2][0, j]) == (a, b, t) for j, a, b, t in gates): n[size] += 1
    return n


def check():
    """the module's value in every cell as the move computes it, and the loss after the move, against a plain
    evaluation in numpy (gate by gate, cell by cell)"""
    import sys
    from wide_descent import Wide, step
    from pair_descent import rd
    rng = np.random.default_rng(0); tested = {'demand': 0, 'random': 0}
    for name, n, K in (('a + b + c', 5, 24), ('a * b', 3, 20), ('root(a)', 3, 24)):
        parts = [(n, *rd.data(name, n, 100, rng))] + ([(n - 1, *rd.data(name, n - 1, 100, rng))] if name != 'a * b' else [])
        w = Wide(name, parts, K, 5); M = w.M
        def plain(c):
            V = list(w.X.astype(int)); S = np.zeros((len(w.Y), w.C), int)
            for i in range(M):
                for k in range(K):
                    v = c[2][0, k] >> (V[w.ad[i, c[0][0, k]]] + 2 * V[w.ad[i, c[1][0, k]]]) & 1; V.append(v)
                    if w.vo[i, k] >= 0: S[w.vo[i, k]] += 2 * (v == w.Y[w.vo[i, k]]) - 1
            l = np.zeros(w.C)
            for row in w.order:
                good = np.ones(w.C, bool)
                for j in row[row >= 0]:
                    l += np.where(good, np.log1p(np.exp(-S[j] * w.sc)), np.log(2)); good &= S[j] > 0
            return l.sum(), np.array(V)
        for rep in range(12):
            c = w.random(rng)
            for _ in range(4): step(w, c, rng, 8, 16, .5, .5, 0, 4, 2, 0., 12)
            mode = 'random' if rep % 2 else 'demand'
            lv = w.live(c); use = lv[w.d:].reshape(M, K); used = use.any(0)
            k0 = int(rng.choice(np.flatnonzero(used))); L0 = plain(c)[0]
            d, _, _ = make_room(w, c, used, k0)  # renumbering keeps the function
            assert abs(plain(d)[0] - L0) < 1e-6 * max(1, L0) and abs(w.loss(d) - L0) < 1e-6 * max(1, L0), (name, 'make_room')
            for q_ in range(3): c[q_][:] = d[q_]
            tested['make_room'] = tested.get('make_room', 0) + 1
            lv = w.live(c); use = lv[w.d:].reshape(M, K); used = use.any(0)
            for k in rng.permutation(np.flatnonzero(used)):
                rows = np.flatnonzero(use[:, k]).astype(np.int64); w.loss(c); q, _ = w.flips(c, w.d + rows * K + k); w.loss(c)
                r = module_move(w, c, rng, int(k), q, rows, used, mode, 6, 3)
                if r is None: continue
                writes, size, g, spec = r
                pred = predicted_top(w, c, int(k), used, writes, spec)
                for j, a, b, t in writes: c[0][0, j], c[1][0, j], c[2][0, j] = a, b, t
                L, V = plain(c); top = writes[-3][0]
                real = V[w.d + np.arange(M) * K + top].astype(bool)
                assert np.array_equal(pred, real), (name, rep, spec)
                assert abs(w.loss(c) - L) < 1e-6 * max(1, L), (name, w.loss(c), L)
                tested[mode] += 1; tested[spec[0]] = tested.get(spec[0], 0) + 1; break
        print(name, 'K', K, ': module values in every cell and loss after the move agree with plain evaluation', flush=True)
    print('modules tested:', tested)



def make_room(w, c, used, k):
    """renumber the slots, keeping their order, so that every free slot lies just below slot k (votes stay where
    they are): used slots below k at the bottom, k and the used non-vote slots above it just under the votes.
    The circuit computes the same. Returns (new circuit, new k, new used)"""
    K, own, nin = w.K, w.own, w.nin; blocks = (own - nin) // K; nv = K - w.votes
    low = [j for j in range(min(k, nv)) if used[j]]; high = [j for j in range(k, nv) if used[j]] if k < nv else []
    new = {}
    for i, j in enumerate(low): new[j] = i
    for i, j in enumerate(reversed(high)): new[j] = nv - 1 - i
    for j in range(nv, K): new[j] = j
    def code(x):  # a wire to a slot nobody uses is one the table ignores: it reads the constant 0 instead
        if x >= own: return own + new[x - own] if x - own in new else 0
        if x >= nin: b, j = divmod(x - nin, K); return nin + b * K + new[j] if j in new else 0
        return x
    d = [w_.copy() for w_ in c]
    free = [j for j in range(K) if j not in new.values()]
    for j in free: d[0][0, j], d[1][0, j], d[2][0, j] = 0, 0, 0  # placeholders, unused
    for j, nj in new.items():
        if j < nv and not used[j]: continue
        d[0][0, nj], d[1][0, nj], d[2][0, nj] = code(int(c[0][0, j])), code(int(c[1][0, j])), c[2][0, j]
    nu = np.zeros(K, bool); nu[[new[j] for j in new if used[j] or j >= nv]] = True
    return d, new.get(k, k), nu


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['check']: check()
