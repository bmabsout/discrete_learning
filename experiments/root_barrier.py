"""
Diagnosis of the square root: how far is a circuit that the search can repair from the hand-made pattern?

  steep    exact steepest descent: every gate on any two signals for every slot, from the reference with
           m slots replaced by random gates
  frozen   all gates of the reference but m are held fixed; replica exchange with the proposals of
           pair_descent.c, with or without exact draws of a whole slot. Sweeps until the circuit is right at 24 bits
  energy   loss + description of the reference and of saved circuits, at several prices

  python root_barrier.py steep | frozen [m ...] | energy FILE.npz ...
"""
import multiprocessing as mp
import sys

import numpy as np

import repeat_exchange
import root_reference
from pair_descent import LIB, D, I, P, Task, rd, right, table, time

L = table(5, 1.)


def used(c, K, votes=5, base=11):
    st, u = list(range(K - votes, K)), np.zeros(K, bool)
    u[st] = True
    while st:
        k = st.pop()
        q = rd.needs(int(c[2][k]))
        for bit, x in ((1, c[0][k]), (2, c[1][k])):
            if q & bit and x >= base and not u[(x - base) % K]:
                u[(x - base) % K] = True
                st.append((x - base) % K)
    return u


def steep(a):
    n, m, unit, seed = a
    rng = np.random.default_rng(seed)
    s = Task(rng, 'root(a)', (n,), 64, 24, 5, 1)
    c = [w.astype(np.int64).copy() for w in root_reference.hand()]
    r = s.random(rng)
    for k in rng.choice(11, m, replace=False):
        for w, x in zip(c, r):
            w[k] = x[k]
    best, g, e, steps = 1e30, np.zeros((4, 3), np.int64), np.zeros(4), 0
    while steps < 25:
        q = (best,)
        for k in np.flatnonzero(used(c, 24)):
            LIB.draw(*s.head(L), *map(P, c), I(int(k)), D(unit), D(1.), I(4), P(g), P(e))
            z = e.argmin()
            if e[z] < q[0] - 1e-6:
                q = (e[z], k, *g[z])
        if len(q) == 1:
            break
        best, steps = q[0], steps + 1
        c[0][q[1]], c[1][q[1]], c[2][q[1]] = q[2:]
    return right(c, 'root(a)', 12, 60, 24) == 0


def frozen(a):
    n, m, exact, seed, limit = a
    rng = np.random.default_rng(seed)
    K0, K, R = 24, 30, 4
    s = Task(rng, 'root(a)', (n,), 512, K, 5, 1)
    heat, H = np.geomspace(8, 40, R), root_reference.hand()
    x = lambda v: int(v) if v < 11 else 11 + ((int(v) - 11) // K0) * K + (int(v) - 11) % K0 + 6  # the same signal with 6 more slots
    gone, cs, fx = set(rng.choice(11, m, replace=False).tolist()), [], []
    for _ in range(R):
        c, g = s.random(rng), np.zeros(K, np.int64)
        for k in list(range(11)) + list(range(19, 24)):
            if k not in gone:
                for q in range(3):
                    c[q][k + 6] = H[q][k] if q == 2 else x(H[q][k])
                g[k + 6] = 1
        for q in (0, 1):
            c[q][:] = np.minimum(c[q], s.codes - K + np.arange(K) - 1)
        cs.append(c)
        fx.append(g)
    lo, u, sw, r = np.zeros(R), np.zeros(R), 0, 0
    while sw < limit:
        for i in range(R):
            lo[i], u[i], _ = s.climb(int(rng.integers(1 << 30)), L, cs[i], 1., 1., heat[i], heat[i], 5, 12, .5, 1024, exact=exact, fixed=fx[i])
            sw += 5
            if s.wrong(cs[i]) < 2 and right(cs[i], 'root(a)', 12, 60, K) == 0:
                return sw
        E = lo + 12.5 * u
        r += 1
        for i in range(r % 2, R - 1, 2):
            if np.log(rng.random()) < (E[i] - E[i + 1]) * (1 / heat[i] - 1 / heat[i + 1]):
                cs[i], cs[i + 1] = cs[i + 1], cs[i]
                fx[i], fx[i + 1] = fx[i + 1], fx[i]
    return None


def energy(paths, seed=32):
    parts = repeat_exchange.data('root(a)', 4, 400, np.random.default_rng(seed), 1)
    for f in ['reference'] + paths:
        c = [w.astype(np.int64) for w in root_reference.hand()] if f == 'reference' else [np.load(f)[w].astype(np.int64) for w in 'ABT']
        K = len(c[0])
        s = repeat_exchange.Set('root(a)', parts, K, 5, 1)
        lo, unit, n = s.probe(L, c, 0, 0)[0] - s.C * len(s.Y) * L[-1], 2 * np.log(s.codes) + np.log(16), used(c, K).sum()
        print(f, 'extra loss %.1f slots %d |' % (lo, n), ' '.join('price %g: %.0f' % (p, lo + p * unit * n) for p in (1, .5, .35, .2, .1)))


if __name__ == '__main__':
    with mp.get_context('fork').Pool(4) as pool:
        if sys.argv[1] == 'steep':
            for unit in (12.5, 2.):
                for m in (1, 2, 3, 4, 6):
                    print('n 5, price', unit / 12.5, 'damaged', m, 'recovered', sum(pool.map(steep, [(5, m, unit, i) for i in range(12)])), 'of 12', flush=True)
        if sys.argv[1] == 'frozen':
            for m in map(int, sys.argv[2:] or [1, 2, 3]):
                for exact in (0., 1.):
                    t = time.time()
                    r = pool.map(frozen, [(5, m, exact, i, 3000 if not exact else 300) for i in range(8)], chunksize=1)
                    print(f'n 5, missing {m}, exact draws {exact:g}: found {sum(x is not None for x in r)}/8, sweeps {sorted(x for x in r if x)}, {time.time() - t:.0f}s', flush=True)
    if sys.argv[1] == 'energy':
        energy(sys.argv[2:])
