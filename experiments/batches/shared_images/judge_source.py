"""Part A, the criteria as registered. python judge_source.py DIR SEED ...   (a comparison is 'met' if it holds in at least 5 of 6 seeds, unless said otherwise)"""
import pickle, sys, numpy as np
DIR, seeds = sys.argv[1], sys.argv[2:]; NS = (10, 30, 100, 300); F = ('held', 'letters', 'photos')
D = [{(f, n): pickle.load(open(f'{DIR}/{s}_{f}{n}.pkl', 'rb')) for f in F for n in NS} for s in seeds]; arms = list(D[0]['held', 10]['A'])
def e(arm, f, ns, r='votes'): return np.array([np.mean([100 * np.mean(d[f, n][r][arm, f, n]) for n in ns]) for d in D])
P, Q, H, E, R = 'learned: photographs', 'learned: drawings', 'learned: half and half', 'four strong edges', 'random'
need = lambda k: k >= np.ceil(5 / 6 * len(D))
def less(p, a, b, f, ns):
    x, y = e(a, f, ns), e(b, f, ns); k = int((x < y).sum()); print(p, f, ns, '|', a, np.round(x, 2), '|', b, np.round(y, 2), '| mean difference %.2f, lower in %d' % ((x - y).mean(), k), 'MET' if need(k) else 'not met')
less('A1', Q, P, 'letters', (30,)); less('A2', P, Q, 'photos', (30, 100, 300))
d = {f: e(H, f, (30, 100, 300)) - np.minimum(e(P, f, (30, 100, 300)).mean(), e(Q, f, (30, 100, 300)).mean()) for f in ('letters', 'photos')}
print('A3 half and half minus the better single source, means:', {f: round(v.mean(), 2) for f, v in d.items()}, 'MET' if all(v.mean() <= .5 for v in d.values()) else 'not met')
less('A4', E, P, 'photos', (30, 100, 300)); less('A5', 'best order: photographs', P, 'photos', (30, 100, 300))
x = e(R, 'letters', (30,)) - e(P, 'letters', (30,)); print('A6 random minus photographs on letters at 30', np.round(x, 2), 'MET' if need(int((x >= 2).sum())) else 'not met')
for r in ('votes', 'linear'):
    for f in F:
        print(f'\n{r}, {f}: mean error % at', *NS, '| at 30 per seed')
        for a in arms: print(f'  {a:28s}', *('%6.2f' % e(a, f, (n,), r).mean() for n in NS), '|', *('%6.2f' % v for v in e(a, f, (30,), r)))
