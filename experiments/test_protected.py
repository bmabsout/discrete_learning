"""Tests of protected_descent against check_root_protected.py (independent): wrong numbers, and the loss after climbing"""
import math
import numpy as np
import check_root_protected as cr
from protected_descent import PSet, MAJ
from pair_descent import rd, table
L = table(5, 1.); rng = np.random.default_rng(5); K, G = 48, 8
for n in (2, 3, 4):
    X, Y = rd.data('root(a)', n, 300, rng); W = n + 2
    a = [sum(int(X[1 + 2 * (2 * i * W + j), z]) << (2 * (n - 1 - i) + j) for i in range(n) for j in range(2)) for z in range(X.shape[1])]
    s = PSet('root(a)', [(n, X, Y)], K, 5, 1, G)
    for rep in range(6):
        c = s.random(rng)
        if rep % 2:
            lo, u, _ = s.climb(rep, L, c, .2, .2, 5., 5., 3)
            assert abs(lo - s.probe(L, c, 0, 0)[0]) < 1e-3, (lo, s.probe(L, c, 0, 0)[0])
            assert all(c[2][k] == MAJ for k in s.prot)
        z = {'A': c[0], 'B': c[1], 'T': c[2]}
        mine = sum(cr.root(z, x, n) != math.isqrt(x) for x in a[:s.C])
        assert mine == s.wrong(c), (n, rep, mine, s.wrong(c))
        print(n, rep, 'wrong', mine, 'agrees', flush=True)
print('protected engine agrees with check_root_protected.py')
