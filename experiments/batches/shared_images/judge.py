"""The ten criteria, as registered. judge.py run.pkl ..."""
import itertools, pickle, sys, numpy as np
D = [pickle.load(open(f, 'rb')) for f in sys.argv[1:]]; S = [d['seed'] for d in D]
GROUP = {'one task': [f'one task {j}' for j in range(3)], 'one task, 4000': [f'one task, all images {j}' for j in range(2)], 'random': [f'random {j}' for j in range(3)]}
def e(arm, fam, n=30, what='votes'): return np.array([100 * np.mean([d[what][a, fam, n] for a in GROUP.get(arm, [arm])]) for d in D])
def show(p, a, b, tag=''):
    d = a - b; print(p, tag, 'shared/first', np.round(a, 2), 'other', np.round(b, 2), 'mean difference %.2f, t %.1f' % (d.mean(), d.mean() / (d.std(ddof=1) / len(d) ** .5)), 'better in %d of %d' % ((d < 0).sum(), len(d)), 'MET' if (d < 0).sum() >= 5 else 'not met')
print('seeds', S)
for p, f in (('P1', 'letters'), ('P3', 'held')):
    for b in ('random', 'one task', 'shuffled40', 'own'): show(p, e('shared40', f), e(b, f), f + ' ' + b)
    show(p + ' (extra)', e('shared40', f), e('one task, 4000', f), f + ' one task, 4000 per side')
show('P2', e('shared40', 'letters'), e('known mixed', 'letters'), 'mixed')
for f in ('held', 'cifar'): show('  (extra)', e('shared40', f), e('known mixed', f), f + ' mixed')
show('P4', e('shared40', 'cifar'), e('random', 'cifar'), 'cifar random')
print('P5 letters 40 / 5 / one', *[np.round(e(a, 'letters').mean(), 2) for a in ('shared40', 'shared5', 'one task')])
b = lambda a: (e(a, 'letters') + e(a, 'held')) / 2
show('P6', b('shared40'), b('sum40'), 'helped against sum')
show('P7', e('shared40', 'letters'), e('binary net', 'letters'), 'binary net')
show('P8', e('shared40', 'letters', 30, 'linear'), e('known pixel only', 'letters', 30, 'linear'), 'pixels, linear')
w = np.sum([d['seen'] for d in D], 0).astype(float); w[[0, 511]] = 0; w /= w.sum()
one = lambda a, b: max((w * (a == b)).sum(), (w * (a != b)).sum())
pair = lambda g, h: max(np.mean([one(g[o], h[p[o]]) for o in (0, 1)]) for p in ((0, 1), (1, 0)))
def xor(g, h):          # also allowing an output of h to be replaced by the XOR of its two
    h = [h[0], h[1], h[0] ^ h[1]]; return max(np.mean([one(g[o], h[p[o]]) for o in (0, 1)]) for p in itertools.permutations(range(3), 2))
for n, f in (('P9', pair), ('with XOR', xor)):
    m = {a: np.mean([f(x['G'][a], y['G'][a]) for x, y in itertools.combinations(D, 2)]) for a in ('shared40', 'shuffled40', 'random 0', 'sum40', 'shared5', 'one task 0', 'binary net')}
    print(n, {k: round(float(v), 3) for k, v in m.items()}, 'same data, two starts %.3f' % np.mean([f(d['G']['shared40'], d['G']['shared40 start 2']) for d in D]), 'difference %.3f' % (m['shared40'] - m['shuffled40']))
lead = lambda n: (e('own', 'letters', n) - e('shared40', 'letters', n)).mean()
print('P10 lead over own at 10 %.2f, at 300 %.2f' % (lead(10), lead(300)))
