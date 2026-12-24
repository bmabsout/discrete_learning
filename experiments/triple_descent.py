"""
Python side of triple_descent.c: repeating circuits of three-input gates (8-entry tables). A circuit is
[a, b, c, t]: wires and table of every slot; the gate gives bit (x + 2y + 4z) of t. Description of a gate:
3 wires and 8 table bits, 3 ln(codes) + ln 256 nats. Layouts and data as in repeat_exchange.py.
  python triple_descent.py   # tests against a plain evaluation
"""
import ctypes, os, subprocess
import numpy as np
import repeat_exchange as rx
from pair_descent import I, D, P, rd, table
here = os.path.dirname(os.path.abspath(__file__))


def library():
    src, lib = os.path.join(here, 'triple_descent.c'), os.path.join(here, 'libtriple_descent.so')
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(src):
        subprocess.run(['gcc', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', '-o', lib, src, '-lm'], check=True)
    l = ctypes.CDLL(lib)
    for f in (l.climb, l.probe, l.steepest): f.restype = ctypes.c_double
    l.rank.restype = ctypes.c_int64; l.grade.restype = None
    return l


LIB = library()


class Set3(rx.Set):
    arity = 3
    def nats(s): return 3 * np.log(s.codes) + np.log(256)
    def random(s, rng):
        own = s.codes - s.K
        return [rng.integers(0, own + np.arange(s.K)).astype(np.int64) for _ in range(3)] + [rng.integers(1, 255, s.K).astype(np.int64)]
    def climb(s, seed, L, c, unit, h, sweeps, many=12, T=12, cap=1024, fixed=None):
        fx = np.zeros(s.K, np.int64) if fixed is None else fixed; st = np.zeros(2)
        LIB.climb(I(seed), *s.head(L), D(unit), D(h), I(sweeps), I(many), I(T), I(cap), P(fx), *map(P, c), P(st))
        return st[0], int(st[1])
    def probe(s, L, c, i=0, k=0, flips=False):
        q = np.zeros(512, np.float32)
        l = LIB.probe(*s.head(L), *map(P, c), I(i), I(k), P(q) if flips else None)
        return l, q
    def wrong(s, c):
        w = np.zeros(8, np.uint64); LIB.grade(*s.head(table(5, 1.)), *map(P, c), P(w)); return int(sum(bin(int(x)).count('1') for x in w))
    def steepest(s, L, c, unit, many=64, fixed=None):
        fx = np.zeros(s.K, np.int64) if fixed is None else fixed; out = np.zeros(5, np.int64)
        e = LIB.steepest(*s.head(L), *map(P, c), P(fx), D(unit), I(many), P(out)); return e, out
    def rank(s, L, c, k, gate):
        tot = np.zeros(1, np.int64); r = LIB.rank(*s.head(L), *map(P, c), I(k), *[I(int(v)) for v in gate], P(tot)); return int(r), int(tot[0])


def check():
    """flip effects, loss and wrong numbers against a plain evaluation in numpy"""
    rng = np.random.default_rng(0); L = table(5, 1.)
    for name, n in (('root(a)', 3), ('a + b + c', 4), ('a * b', 3)):
        X, Y = rd.data(name, n, 100, rng); s = Set3(name, [(n, X, Y)], 12, 5, 1); M, K = len(s.ad), s.K
        def full(c, ov=None):
            V = list(s.X.astype(int)); S = np.zeros((len(s.Y), s.C), int)
            for i in range(M):
                for k in range(K):
                    v = c[3][k] >> (V[s.ad[i, c[0][k]]] + 2 * V[s.ad[i, c[1][k]]] + 4 * V[s.ad[i, c[2][k]]]) & 1
                    if ov and ov[:2] == (i, k): v = np.full(s.C, ov[2])
                    V.append(v)
                    if s.vo[i, k] >= 0: S[s.vo[i, k]] += 2 * v - 1
            m = (2 * s.Y.astype(int) - 1) * S; l = np.log1p(np.exp(-m / 5 ** .5)); good = np.ones(s.C, bool)
            for j in [s.vo[i, K - 1] for i in range(M) if s.vo[i, K - 1] >= 0]: l[j] = np.where(good, l[j], np.log(2)); good &= m[j] > 0
            return l.sum(0), (~good).sum()
        for rep in range(8):
            c = s.random(rng)
            if rep % 2: s.climb(rep, L, c, 2., 3., 2)
            l, bad = full(c); e, _ = s.probe(L, c); assert abs(e - l.sum()) < 1e-3, (e, l.sum()); assert s.wrong(c) == bad, (s.wrong(c), bad)
            for _ in range(10):
                i, k = int(rng.integers(M)), int(rng.integers(K)); _, q = s.probe(L, c, i, k, True)
                r = full(c, (i, k, 0))[0] - full(c, (i, k, 1))[0]
                # q is 0 where the slot is not live in that cell (no effect)
                assert np.abs(q[:s.C] - r).max() < 1e-3 or np.abs(r).max() < 1e-6 or not q.any(), (name, rep, np.abs(q[:s.C] - r).max())
        print(name, 'loss, wrong numbers and flip effects agree with plain evaluation')


if __name__ == '__main__':
    check()
