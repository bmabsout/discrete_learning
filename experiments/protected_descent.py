"""
Protected form for repeating circuits: what a cell passes on is a majority of 3 copies. The pattern has
`groups` protected slots (table MAJ = 16, fixed): each is the majority of the three slots just before it
in the same cell. Other cells can read only these protected slots (any other neighbour slot reads as 0).
Within a cell every slot can be read. Layout of the K slots: groups blocks of [free, copy, copy, copy, MAJ],
then free slots, then the 5 votes. Runs on protected_descent.c (pair_descent.c plus MAJ slots).
"""
import ctypes, os, subprocess
import numpy as np
import repeat_exchange as rx
from pair_descent import I, D, P, rd
here = os.path.dirname(os.path.abspath(__file__))
MAJ = 16


def library():
    src, lib = os.path.join(here, 'protected_descent.c'), os.path.join(here, 'libprotected_descent.so')
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(src):
        subprocess.run(['gcc', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', '-o', lib, src, '-lm'], check=True)
    l = ctypes.CDLL(lib); l.climb.restype = l.probe.restype = ctypes.c_double; l.grade.restype = None; return l


LIB = library()


def layout(K, groups):
    prot = np.array([5 * g + 4 for g in range(groups)], np.int64)
    assert groups * 5 <= K - 5
    return prot


class PSet(rx.Set):
    def __init__(s, name, parts, K, votes, mode, groups):
        super().__init__(name, parts, K, votes, mode)
        s.prot = layout(K, groups); s.fixed = np.zeros(K, np.int64); s.fixed[s.prot] = 1
        hide = np.ones(K, bool); hide[s.prot] = False
        own = s.codes - K
        for x in range(s.base, own):
            if hide[(x - s.base) % K]: s.ad[:, x] = 0
    def fix(s, c):
        for k in s.prot: c[0][k] = c[1][k] = 0; c[2][k] = MAJ
        return c
    def random(s, rng): return s.fix(super().random(rng))
    def climb(s, seed, L, c, price0, price1, h0, h1, sweeps, many=12, pair=.5, cap=2048, tries=0, scan=0., exact=0., fixed=None):
        st = np.zeros(2); n = np.zeros(6, np.int64); fx = s.fixed.copy()
        LIB.climb(I(seed), *s.head(L), D(price0), D(price1), D(h0), D(h1), I(sweeps), I(many), D(pair), I(cap), I(0), D(scan), D(0.), P(fx), *map(P, c), P(st), P(n))
        return st[0], int(st[1]), n
    def probe(s, L, c, i, k):
        q = np.zeros(512, np.float32); return LIB.probe(*s.head(L), *map(P, c), I(i), I(k), P(q)), q
    def wrong(s, c):
        w = np.zeros(8, np.uint64); LIB.grade(*s.head(np.zeros(16)), *map(P, c), P(w)); return int(sum(bin(int(x)).count('1') for x in w))
