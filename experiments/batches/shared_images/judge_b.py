"""Part B: python judge_b.py SEED ...  The start of each arm is the one with the least error on spare images of the learning tasks (counting reader)."""
import pickle, sys, glob, numpy as np
seeds = sys.argv[1:]; R = {}
for s in seeds:
    for f in glob.glob(f'runs/B/{s}_*.pkl'): d = pickle.load(open(f, 'rb')); a = d['arg']; R.setdefault((a[1], a[2], a[3]), {}).setdefault(a[0], []).append(d)
best = lambda ds, r=0: min(ds, key=lambda d: d['spare'][:, r].mean())
def val(k, what, r=0):
    out = []
    for s in map(int, seeds):
        ds = R.get(k, {}).get(s)
        if not ds: out.append(np.nan); continue
        d = best(ds, r); out.append(100 * (d['LL'][r] if what == 'LL' else np.mean([d['test'][n][:, r].mean() for n in what])))
    return np.array(out)
ARMS = ('known', 'g1given', 'true', 'learned', 'random', 'one', 'wide', 'binary', 'real', 'kept', 'votes given')
for kind in ('matched', 'free'):
    for r, name in enumerate(('counting reader', 'linear reader')):
        print(f'\n== world {kind}, {name}: new tasks, error % at 10 30 100 300 | mean of 30-300 per seed | is there an LL, per seed | starts that reach LL error <= 10')
        for k in sorted((k for k in R if k[0] == kind), key=lambda k: (ARMS.index(k[1]), -k[2])):
            n = [d['LL'][r] <= .1 for ds in R[k].values() for d in ds]
            print(f'{k[1]:11s} T{k[2]:<3d}', *('%5.1f' % np.nanmean(val(k, (n_,), r)) for n_ in (10, 30, 100, 300)), '|', *('%5.1f' % v for v in val(k, (30, 100, 300), r)), '|', *('%5.1f' % v for v in val(k, 'LL', r)), f'| {sum(n)} of {len(n)}')
print('\n== criteria (matched world, T 40, mean of 30-300, counting reader; best of the starts by spare images)')
ns = (30, 100, 300); v = lambda a, T=40, kind='matched', what=ns: val((kind, a, T), what, 0); need = np.ceil(5 / 6 * len(seeds))
def met(p, ok, note, need=need): print(p, note, int(ok.sum()), 'of', len(seeds), 'MET' if ok.sum() >= need else 'not met')
met('B1', v('one') - v('learned') >= 3, 'both learned at least 3 points better than one table')
met('B2', v('learned') < v('random'), 'a learned first layer better than a random one')
met('B3', v('true', what='LL') <= 10, 'on the known g1, g2 becomes the part (LL error <= 10)', np.ceil(4 / 6 * len(seeds)))
met('B4', v('learned', what='LL') <= 10, 'both learned: g2 becomes the part (LL error <= 10)', np.ceil(4 / 6 * len(seeds)))
met('B5', (v('votes given', what='LL') <= 10) & (v('kept', what='LL') <= 10), 'votes given AND started there: the part')
met('B6', (v('learned') < v('binary')) & (v('learned') < v('real')), 'both learned better than both networks')
met('B7', v('wide') < v('learned'), 'one wide table better than two layers')
met('B8', v('learned') < v('learned', 5), '40 tasks better than 5 tasks, same total')
met('B9', v('learned', kind='free') < v('one', kind='free'), 'free world: two layers better than one table')
met('B10', v('real', kind='free') < v('learned', kind='free'), 'free world: the real network better than two layers')
