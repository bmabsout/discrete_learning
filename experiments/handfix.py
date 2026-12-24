"""
Round 7, step 1: add a correct two-bit carry (h, l: carry = 2h + l) by hand to a stuck a + b + c circuit and see
whether the loss drops. Codes of a + b + c cells (K slots): 0 the constant, 1..3 bits of a, b, c here,
4..9 the inputs of the two cells before, 10..10+K-1 the gates of the cell before, then of the one before that,
then own slots. Tables: index = A + 2 B, bit t of the table is the output for index t.
  python handfix.py circuit.npz seed=902
"""
import sys
import numpy as np
import root_data as rdat
from wide_descent import Wide
from check_sum_wide import add
import random

XOR, AND, OR, COPYA = 6, 8, 14, 10


def build(c, K, free, reuse=None):
    """the adder in free slots (in this order); returns the changed circuit and the list of changed slots.
    reuse: names of signals that already exist, as {name: code} (then they are not built)"""
    c = [w.copy() for w in c]; own = 10 + 2 * K; slot = iter(free); code = dict(reuse or {}); changed = []
    plan = [('x1', XOR, 'a', 'b'), ('p', XOR, 'x1', 'c'), ('g1', AND, 'a', 'b'), ('g2', AND, 'c', 'x1'), ('m', OR, 'g1', 'g2'),
            ('pl', AND, 'p', 'lP'), ('out', XOR, 'p', 'lP'), ('t1', XOR, 'm', 'hP'), ('L', XOR, 't1', 'pl'),
            ('u', OR, 'hP', 'pl'), ('H', AND, 'm', 'u')]
    base = {'a': 1, 'b': 2, 'c': 3}
    # L and H must be known before they are placed (the next cell reads them): place everything first
    names = [n for n, *_ in plan if n not in code]; where = {}
    for n in names: where[n] = next(slot)
    for n, k in where.items(): code[n] = own + k
    code.update(base)
    if 'lP' not in code: code['lP'] = 10 + where['L']
    if 'hP' not in code: code['hP'] = 10 + where['H']
    for n, t, x, y in plan:
        if n not in where: continue
        k = where[n]; cx, cy = code[x], code[y]
        if cx < 0: t = sum((t >> ((1 - i % 2) + 2 * (i // 2)) & 1) << i for i in range(4)); cx = -cx  # A inverted
        if cy < 0: t = sum((t >> (i % 2 + 2 * (1 - i // 2)) & 1) << i for i in range(4)); cy = -cy  # B inverted
        c[0][0, k], c[1][0, k], c[2][0, k] = cx, cy, t; changed.append(k)
    return c, changed, code


def main(path, seed, cut=5):
    z = np.load(path); votes = int(z['votes']); c = [np.atleast_2d(z[k]).astype(np.int64) for k in 'ABT']; K = c[0].shape[1]
    s = Wide('a + b + c', rdat.draw('a + b + c', 6, 512, np.random.default_rng(seed + 10 ** 6)), K, votes)
    used = s.used(c)[0]; free = [k for k in range(K - votes) if not used[k]]
    rng = random.Random(3); tests = [[rng.getrandbits(16) for _ in range(3)] for _ in range(2000)]
    def report(tag, cc, n):
        zz = dict(A=cc[0], B=cc[1], T=cc[2], votes=votes)
        right = sum(add(zz, t, 16) == sum(t) for t in tests)
        print(f'{tag}: {n} slots changed, common-set loss {s.loss(cc):.1f}, wrong {100 * s.wrong(cc)[0]:.2f}% numbers, 16-bit sums right {right}/2000', flush=True)
    report('as found', c, 0)
    c1, ch, code = build(c, K, free)
    for v in range(K - votes, K)[:3]:  # 3 of the 5 votes read the new output: the majority follows it
        c1[0][0, v], c1[1][0, v], c1[2][0, v] = code['out'], code['out'], COPYA
    report('+ full two-bit-carry adder (11 gates) + 3 votes', c1, len(ch) + 3)
    return s, c, c1, free, code, report


if __name__ == '__main__' and not (len(sys.argv) > 2 and sys.argv[2] in ('small', 'prune')):
    p = dict(seed=902)
    for x in sys.argv[2:]: k, v = x.split('='); p[k] = int(v)
    main(sys.argv[1], p['seed'])


def smallest(path, seed):
    """drop hand gates that an existing signal of the found circuit already computes (equal in every cell and case
    of the common set); returns the count of changed slots"""
    s, c, c1, free, code, report = main(path, seed)
    K = c[0].shape[1]; own = 10 + 2 * K; used = s.used(c)[0]
    def values(cc):
        s.loss(cc); bits = np.unpackbits(s.V.view(np.uint8), axis=1, bitorder='little')[:, :s.C]
        return lambda x: bits[s.ad[:, x]]  # (cells, cases) of code x
    val = values(c1)
    keep = [k for k in range(K) if used[k] and k < K - s.votes]  # found slots the fix did not change (not the votes)
    existing = list(range(1, 10)) + [10 + k for k in keep] + [10 + K + k for k in keep] + [own + k for k in keep]
    names = ['x1', 'p', 'g1', 'g2', 'm', 'pl', 'out', 't1', 'L', 'u', 'H']
    reuse = {}
    for n in names:
        v = val(code[n])
        for x in existing:
            if np.array_equal(val(x), v): reuse[n] = x; break
            if np.array_equal(1 - val(x), v): reuse[n] = -x; break  # the complement: readers' tables absorb it
    print('hand signals an existing signal already computes:', {n: int(x) for n, x in reuse.items()} or 'none', flush=True)
    c2, ch, code2 = build(c, K, free, reuse)
    o = code2['out']
    for v in range(K - s.votes, K)[:3]:
        c2[0][0, v], c2[1][0, v], c2[2][0, v] = abs(o), abs(o), COPYA if o > 0 else 5  # 5: not A
    report('+ the adder without what exists + 3 votes', c2, len(ch) + 3)


if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[2] == 'small':
    smallest(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 902)


def prune(path, seed):
    """take back the 14 changes one at a time (votes first, then gates from the last), keeping a revert when the
    common set stays fully right"""
    s, c, c1, free, code, report = main(path, seed)
    K = c[0].shape[1]; cur = [w.copy() for w in c1]
    diff = [k for k in range(K) if any(cur[q][0, k] != c[q][0, k] for q in range(3))]
    for k in sorted(diff, key=lambda k: -k):
        old = [cur[q][0, k] for q in range(3)]
        for q in range(3): cur[q][0, k] = c[q][0, k]
        if s.wrong(cur)[0] > 0:
            for q in range(3): cur[q][0, k] = old[q]
    left = [k for k in range(K) if any(cur[q][0, k] != c[q][0, k] for q in range(3))]
    report(f'pruned: kept changes in slots {left}', cur, len(left))


if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[2] == 'prune':
    prune(sys.argv[1], int(sys.argv[3]))
