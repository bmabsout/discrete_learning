"""What g computes: look.py PICTURE run.pkl ... ; prints agreement between seeds, dependence on bits, nearest known function; draws g"""
import pickle, sys, itertools
import numpy as np
from shared_g import known, KNOWN
D = [pickle.load(open(f, 'rb')) for f in sys.argv[2:]]
w = np.sum([d['seen'] for d in D], 0).astype(float); w[[0, 511]] = 0; w /= w.sum()
eq = lambda a, b: float((w * (a == b)).sum())
one = lambda a, b: max(eq(a, b), 1 - eq(a, b))
pair = lambda g, h: max(np.mean([one(g[o], h[p[o]]) for o in range(2)]) for p in ((0, 1), (1, 0)))
for arm in ('shared40', 'sum40', 'half40', 'shared5', 'one task 0', 'shuffled40', 'random 0', 'binary net'):
    v = [pair(a['G'][arm], b['G'][arm]) for a, b in itertools.combinations(D, 2)]
    print('agreement between seeds %-12s' % arm, '%.3f' % np.mean(v) if v else '-', '| two starts, same data', '%.3f' % np.mean([pair(d['G']['shared40'], d['G']['shared40 start 2']) for d in D]) if arm == 'shared40' else '')
bits = (np.arange(512)[:, None] >> np.arange(9)) & 1
lib = {}
for n in KNOWN:
    for o, t in enumerate(known(n, 4)): lib[f'{n}{o}'] = t
for j in range(9): lib[f'pixel{j}'] = bits[:, j]
for c in range(1, 9): lib[f'count>={c}'] = bits.sum(1) >= c
b = bits.reshape(-1, 3, 3); ud, lr = b[:, 0].sum(1) - b[:, 2].sum(1), b[:, :, 0].sum(1) - b[:, :, 2].sum(1)
lib['edge lies flat, not upright'] = abs(ud) > abs(lr)       # added after the smoke run on seed 7
lib['the same, >='] = abs(ud) >= abs(lr)
lib['corner sum'] = (ud + lr) > 0; lib['corner difference'] = (ud - lr) > 0
A = np.c_[2 * bits - 1, np.ones(512)]
def threshold(t):       # weighted least squares on -1/+1, then the sign: how close to one threshold gate
    s = np.sqrt(w + 1e-6); c = np.linalg.lstsq(A * s[:, None], (2 * t - 1) * s, rcond=None)[0]
    return eq(A @ c > 0, t), c
for d in D:
    for o, t in enumerate(d['G']['shared40']):
        dep = [float((w * (t != t[np.arange(512) ^ (1 << j)])).sum()) for j in range(9)]
        near = sorted(lib, key=lambda n: -one(t, lib[n]))[:3]; q, c = threshold(t)
        print(d['seed'], 'output', o, 'on %.2f' % (w * t).sum(), 'all0->%d all1->%d' % (t[0], t[511]), 'effect of each bit', np.round(dep, 2), '| nearest', [(n, round(one(t, lib[n]), 2)) for n in near], '| one threshold gate %.2f' % q, 'weights', np.round(c / np.abs(c[:9]).max(), 1))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(len(D), 4, figsize=(11, 1.9 * len(D)), squeeze=False, gridspec_kw=dict(width_ratios=[1, 5, 1, 5]))
for r, d in enumerate(D):
    for o, t in enumerate(d['G']['shared40']):
        on, off = (w * t) @ bits / max((w * t).sum(), 1e-9), (w * (1 - t)) @ bits / max((w * (1 - t)).sum(), 1e-9)
        a = ax[r, 2 * o]; a.imshow((on - off).reshape(3, 3), cmap='RdBu_r', vmin=-1, vmax=1); a.set_title(f"seed {d['seed']} output {o}", fontsize=8); a.axis('off')
        a = ax[r, 2 * o + 1]; m = np.full((9, 4 * 9 + 1), .5)
        for half, val in enumerate((1, 0)):
            for i, e in enumerate([e for e in np.argsort(-w) if t[e] == val][:9]):
                m[1 + 4 * half:4 + 4 * half, 1 + 4 * i:4 + 4 * i] = bits[e].reshape(3, 3)
        a.imshow(m, cmap='gray', vmin=0, vmax=1); a.axis('off'); a.set_title('commonest windows: on (above), off (below)', fontsize=8)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=140)
