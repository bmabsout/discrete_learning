"""The thirteen criteria of the library study, as registered. judge_lib.py run.pkl ..."""
import pickle, sys, numpy as np
from math import comb
D = [pickle.load(open(f, 'rb')) for f in sys.argv[1:]]
def e(arm, fams, n=30): return np.array([np.mean([100 * np.mean(d['votes'][arm, f, n]) for f in fams]) for d in D])
def show(p, a, b, fams):
    x, y = e(a, fams), e(b, fams); d = x - y; k = int((d < 0).sum())
    print(p, '+'.join(fams), '|', a, np.round(x, 2), '|', b, np.round(y, 2), '| mean difference %.2f, better in %d' % (d.mean(), k), 'MET' if k >= 5 else 'not met')
L, C = ['letters'], ['cifar']
if 'letters' in D[0]['new']:
    for p, a, b, f in (('L1', 'library 4', 'library 2', L), ('L2', 'library 4', 'four strong edges', L), ('L3', 'library 4', 'four strong edges', C), ('L4', 'library 4', 'known, best order 4', L),
                       ('L5', 'library 4', 'one table 4', ['letters', 'held']), ('L6', 'depth 4', 'library 4', L), ('L7', 'depth 4', 'library 2', L), ('L8', 'depth 4', 'library 2 + random, composed', L),
                       ('L9', 'library 6', 'library 4', L), ('L11', 'library 4', 'binary network 4', L), ('L12', 'library 4', '5 tasks, equal data, 4', L), ('L13', 'library 2', 'described pair', L)):
        show(p, a, b, f)
sign = lambda a, b: sum(comb(a + b, i) for i in range(a, a + b + 1)) / 2 ** (a + b)
good = 0
for d in D:
    r = {x[0]: x for x in d['log']}; p = {n: sign(*r[n][3:]) for n in ('library 4', 'library 6', 'depth, step 0', 'library 4 + composed')}
    ok = p['library 4'] < .05 <= p['library 6']; good += ok
    print('L10', d['seed'], {n: ('%d:%d' % tuple(r[n][3:]), round(v, 3)) for n, v in p.items()}, 'as predicted' if ok else 'not', '| best order', d['order'])
    print('    errors of the three starts', {x[0]: np.round([100 * v for v in x[1]], 2).tolist() for x in d['log']})
print('L10 in', good, 'of', len(D), 'MET' if good >= 4 else 'not met')
