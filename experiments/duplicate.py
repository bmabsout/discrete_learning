"""
Round 8: free the double role of a gate. duplicate() copies a used slot k into a free slot j (j computes the same)
and lets the readers in the NEIGHBOUR cells read the copy, while readers in the same cell and the vote (when k is
a vote) keep the original. The function and the loss stay exactly the same; afterwards output and state can
change separately. split='random': each reader (same cell or not) goes to the copy with probability 1/2.

  python duplicate.py check                       # same function, same loss, in all cells (plain evaluation)
  python duplicate.py demand circuit.npz NAME seed  # exact demand before and after splitting every double role
"""
import sys
import numpy as np
from demand_module import make_room


def readers(w, c, used, k):
    """(slot, side) of used slots reading k in the same cell, and in neighbour cells"""
    own, nin, K = w.own, w.nin, w.K; blocks = (own - nin) // K
    cross = {nin + b * K + k for b in range(blocks)}; same, other = [], []
    for r in range(K):
        if not used[r]: continue
        for side in (0, 1):
            x = int(c[side][0, r])
            if x == own + k: same.append((r, side))
            elif x in cross: other.append((r, side))
    return same, other


def duplicate(w, c, used, k, rng=None, split='cross'):
    """returns (new circuit, copy slot, new k) or None when there is no room / nothing to split.
    The circuit is first renumbered (make_room) so that free slots lie just below k."""
    d, k, used = make_room(w, c, used, k)
    own, nin, K = w.own, w.nin, w.K; blocks = (own - nin) // K
    need = max([int(x) - own for x in (d[0][0, k], d[1][0, k]) if x >= own] + [-1])
    nv = K - w.votes
    free = [j for j in range(need + 1, nv) if not used[j]]
    if not free: return None
    j = free[-1] if free[-1] < k or k >= nv else free[0]
    same, other = readers(w, d, used, k)
    if split == 'cross':
        move = other
        if not move or not (same or k >= nv): return None  # no double role
    else:
        move = [(r, s) for r, s in same + other if rng.random() < .5 and not (r < j and (r, s) in same)]
        if not move: return None
    d[0][0, j], d[1][0, j], d[2][0, j] = d[0][0, k], d[1][0, k], d[2][0, k]
    for r, side in move:
        x = int(d[side][0, r])
        d[side][0, r] = own + j if x == own + k else x - k + j  # same cell, or the same neighbour block
    return d, j, k


def split_all(w, c, rng=None):
    """duplicate every used slot whose output is read both in its own cell (or votes) and in neighbour cells"""
    done = 0; tried = set()
    while True:
        lv = w.live(c); used = lv[w.d:].reshape(w.M, w.K).any(0)
        cand = [k for k in np.flatnonzero(used) if k not in tried]
        if not cand: break
        k = int(cand[0]); tried.add(k)
        r = duplicate(w, c, used, k, rng)
        if r is None: continue
        d, j, k2 = r
        for q in range(3): c[q][:] = d[q]
        tried = {t for t in tried}; done += 1
        if done > w.K: break
    return done


def demand(w, c):
    """for every used slot: cases (instance, case) where flipping it lowers the loss, and the total of those gains"""
    lv = w.live(c); use = lv[w.d:].reshape(w.M, w.K); used = use.any(0); n, tot = 0, 0.
    bits = None
    for k in np.flatnonzero(used):
        rows = np.flatnonzero(use[:, k]); w.loss(c); q, _ = w.flips(c, w.d + rows * w.K + k)
        if bits is None: bits = np.unpackbits(w.V.view(np.uint8), axis=1, bitorder='little')[:, :w.C].astype(bool)
        o = bits[w.d + rows * w.K + k]; want = (q > 0) & ~o | (q < 0) & o
        n += int(want.sum()); tot += float(np.abs(q)[want].sum())
    return n, tot


def check():
    from wide_descent import Wide, step
    from pair_descent import rd
    rng = np.random.default_rng(0); count = 0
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
        for rep in range(10):
            c = w.random(rng)
            for _ in range(4): step(w, c, rng, 8, 16, .5, .5, 0, 4, 2, 0., 12)
            L0, V0 = plain(c); lv = w.live(c); used = lv[w.d:].reshape(M, K).any(0)
            for k in rng.permutation(np.flatnonzero(used)):
                r = duplicate(w, c, used, int(k), rng, 'random' if rep % 2 else 'cross')
                if r is None: continue
                d, j, k2 = r; L1, V1 = plain(d)
                assert abs(L1 - L0) < 1e-6 * max(1, L0) and abs(w.loss(d) - L0) < 1e-6 * max(1, L0), (name, 'loss')
                # the copy computes what the (renumbered) original computes, in every cell
                assert np.array_equal(V1[w.d + np.arange(M) * K + j], V1[w.d + np.arange(M) * K + k2]), (name, 'copy')
                count += 1; break
            c2 = [x.copy() for x in c]; m = split_all(w, c2, rng)
            assert abs(plain(c2)[0] - L0) < 1e-6 * max(1, L0), (name, 'split_all')
        print(name, 'K', K, ': duplication keeps the function and the loss (plain evaluation, every cell)', flush=True)
    print('duplications tested:', count)


if __name__ == '__main__':
    if sys.argv[1] == 'check': check()
    elif sys.argv[1] == 'demand':
        import root_data as rdat
        from wide_descent import Wide
        path, name, seed = sys.argv[2], sys.argv[3], int(sys.argv[4])
        z = np.load(path); c = [np.atleast_2d(z[k]).astype(np.int64).copy() for k in 'ABT']; K = c[0].shape[1]
        w = Wide(name, rdat.draw(name, 6, 512, np.random.default_rng(seed + 10 ** 6)), K, int(z['votes']))
        L0 = w.loss(c); u0 = int(w.used(c).sum()); n0, t0 = demand(w, c)
        m = split_all(w, c); L1 = w.loss(c); n1, t1 = demand(w, c)
        print(f'{path}: loss {L0:.1f}, {u0} slots; demand: {n0} (cell, case) pairs want a flip, total gain {t0:.1f}')
        print(f'  after {m} duplications: loss {L1:.1f}, {int(w.used(c).sum())} slots; demand: {n1} pairs want a flip, total gain {t1:.1f}')
        if len(sys.argv) > 5: np.savez(sys.argv[5], A=c[0], B=c[1], T=c[2], votes=int(z['votes']), own=0, top=6)
