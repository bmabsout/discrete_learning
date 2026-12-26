"""
From the votes of circuits to nats: does the way votes become probabilities decide which structure looks better?
Uses the circuits of image_shifts.py blocks (shared: version fixed, separate: version free) and keeps the votes of every block,
so that scales can be compared without learning again.

  blocks   learn the circuits of one run as image_shifts.py blocks does, change for change, and keep all votes in --votes
  table    shared minus separate over all labels: nats with 1 and with --finer times as many steps of the scale, the standard
           error over labels, and the errors on the same labels. "decided" = beyond 2 standard errors
  lead     only the last block: nats with one sharpness, and with a sharpness for each third of the lead of the first
           class over the second. Fitted on one half of the images, paid on the other, both ways round

  python votes_to_nats.py check
  python votes_to_nats.py blocks --folder DIR --images fashion --places random --version free --seed 1 --votes OUT
  python votes_to_nats.py table --votes OUT
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.environ.get('EXPERIMENTS', HERE)]
from prequential import Mixture, difference, ends

GRID = np.geomspace(.02, 50, 400)
SEEDS, VERSIONS = (1, 2, 3, 4), ('fixed', 'free')


def nats(Z, y, s):
    """Nats of each label; Z (classes, examples), s a sharpness or one per example"""
    L = Z * s
    L = L - L.max(0)
    return np.log(np.exp(L).sum(0)) - L[y, np.arange(len(y))]


def sharpest(Z, y, grid=GRID):
    return grid[np.argmin([nats(Z, y, s).sum() for s in grid])]


def lead(Z):
    t = np.sort(Z, 0)
    return t[-1] - t[-2]


def crossed(Z, y, bins, seed=0):
    """
    Nats of each label, its sharpness fitted on the half without it. bins: groups by lead, cut at the quantiles of the
    fitted half. Their sharpness stays within a factor 2 of the common one: a group without mistakes would want infinity
    """
    half, out, l = np.random.default_rng(seed).permutation(len(y)) % 2, np.empty(len(y)), lead(Z)
    for h in (0, 1):
        fit, pay = half != h, half == h
        one, cuts = sharpest(Z[:, fit], y[fit]), np.quantile(l[fit], np.arange(1, bins) / bins)
        gf, gp, s = np.searchsorted(cuts, l[fit]), np.searchsorted(cuts, l[pay]), np.full(pay.sum(), one)
        if bins > 1:
            for b in range(bins):
                s[gp == b] = sharpest(Z[:, fit][:, gf == b], y[fit][gf == b], one * np.geomspace(.5, 2, 61))
        out[pay] = nats(Z[:, pay], y[pay], s)
    return out


def paid(Z, y, stops, finer):
    """Nats of all labels as image_shifts.py blocks pays them"""
    mix, out = Mixture(finer), [np.full(stops[0], np.log(len(Z)))]
    for a, b in zip(stops, stops[1:]):
        out.append(mix.pay(Z[:, a:b], y[a:b]))
    return np.concatenate(out)


# ---------------------------------------------------------------- the votes

def blocks(a):
    import image_shifts as I
    shared = a.version == 'fixed'
    a.bits, a.starts, a.unlabeled, a.sharp0, a.sharp = 4, 16, 0, .8, .8
    a.gates, a.pick, steps = (2048, 32, 500) if shared else (1024, 16, 1700)
    x, y, xt, yt, where = I.shuffled(a.folder, a.images, a.examples, a.seed)
    cells, _ = I.cells_for(a, x, where)
    W, Wt, region = I.inputs(x, xt, cells, a.bits)
    stops, Z, T = ends(a.examples), np.zeros((10, a.examples)), []
    for k in range(1, len(stops)):
        m, _ = I.circuit(a, W[:, :stops[k - 1]], y[:stops[k - 1]], region, steps, a.seed * 1000 + k)
        unit = 1 / (m.c.votes * m.P) ** .5
        Z[:, stops[k - 1]:stops[k]] = m.run(W[:, stops[k - 1]:stops[k]]) * unit
        T.append(m.run(Wt) * unit)
    np.savez_compressed(f'{a.votes}/{a.images}_{a.places}_{a.version}_{a.seed}.npz', Z=Z, y=y, stops=stops, T=np.array(T), yt=yt)
    first = stops[0]
    print(f'{a.images} {a.places} {a.version} seed {a.seed} | total {paid(Z, y, stops, 1).sum():.0f} nats, finer {paid(Z, y, stops, a.finer).sum():.0f}, wrong {(Z[:, first:].argmax(0) != y[first:]).sum()} of {a.examples - first}', flush=True)


def load(a, images, places, version, seed):
    f = np.load(f'{a.votes}/{images}_{places}_{version}_{seed}.npz')
    return f['Z'], f['y'], list(f['stops']), f['T'], f['yt']


def table(a):
    decided = agree = 0
    word = lambda d, e: ('shared' if d < 0 else 'separate') if abs(d) > 2 * e else '-'
    print(f'shared minus separate, over all labels after the first block | nats, present scales | nats, {a.finer} times finer | errors | decided by nats, by errors')
    for images in ('mnist', 'fashion'):
        for places in ('given', 'found', 'random'):
            every = []
            for seed in SEEDS:
                runs = [load(a, images, places, v, seed) for v in VERSIONS]
                row = [[paid(*r[:3], f) for r in runs] for f in (1, a.finer)] + [[np.where(np.arange(len(r[1])) < r[2][0], 0., r[0].argmax(0) != r[1]) for r in runs]]
                every.append([u - v for u, v in row])
                d = [difference(u, v) for u, v in row]
                n, e = word(*d[1]), word(*d[2])
                if n != '-':
                    decided += 1
                    agree += (d[1][0] < 0) == (d[2][0] < 0) and d[2][0] != 0
                print(f'{images:7} {places:6} seed {seed}', *[f'{v:7.1f} +-{s:5.1f}' for v, s in d], f'{n:8} {e}', sep=' | ')
            mean = np.mean(every, 0)
            d, spread = [difference(v, 0 * v) for v in mean], np.array(every).sum(2).std(0, ddof=1)
            print(f'{images:7} {places:6} mean  ', *[f'{v:7.1f} +-{s:5.1f}' for v, s in d], f'{word(*d[1]):8} {word(*d[2])}', 'spread of the seeds ' + ' '.join(f'{s:.1f}' for s in spread), sep=' | ')
    print(f'decided by nats: {decided} of 24, the errors on the same labels point the same way in {agree}')


def show_lead(a):
    for places in a.places.split(','):
        for seed in SEEDS:
            for v in VERSIONS:
                Z, y, stops, _, _ = load(a, a.images, places, v, seed)
                Z, y = Z[:, stops[-2]:], y[stops[-2]:]
                s, bad = sharpest(Z, y), Z.argmax(0) != y
                n = nats(Z, y, s)
                print(f'{a.images} {places} {v:5} seed {seed} | wrong {100 * bad.mean():.2f}% | sharpness {s:.2f} nats {n.sum():.0f}, right {n[~bad].mean():.3f} wrong {n[bad].mean():.3f} each | crossed '
                      + ' '.join(f'{b} bins {crossed(Z, y, b).sum():.0f}' for b in (1, 2, 3)))


def check():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(10, 40000))
    P = np.exp(2 * Z) / np.exp(2 * Z).sum(0)
    y = (P.cumsum(0) < rng.random(40000)).sum(0)
    assert abs(sharpest(Z, y) / 2 - 1) < .05 and np.allclose(nats(Z, y, 2.), -np.log(P[y, np.arange(40000)]))
    one, three = crossed(Z, y, 1).sum(), crossed(Z, y, 3).sum()
    assert abs(three / one - 1) < .002                      # true probabilities: bins gain nothing
    Q = Z * np.where(lead(Z) > np.median(lead(Z)), 3., 1.)  # too sure where the lead is large
    assert crossed(Q, y, 2).sum() < crossed(Q, y, 1).sum() - 100 and (Q.argmax(0) == Z.argmax(0)).all()
    # paying in blocks: the first at guessing, the others with one mixture that goes on
    mix = Mixture(8)
    plain = [np.full(20, np.log(10)), mix.pay(Z[:, 20:50], y[20:50]), mix.pay(Z[:, 50:90], y[50:90])]
    assert np.array_equal(paid(Z[:, :90], y[:90], [20, 50, 90], 8), np.concatenate(plain))
    print('the true sharpness is found, bins gain nothing on true probabilities and gain where a large lead is too sure, blocks are paid in turn')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'blocks', 'table', 'lead'])
    p.add_argument('--folder')
    p.add_argument('--votes', default='.', help='folder of the votes')
    p.add_argument('--images', choices=['mnist', 'fashion'], default='fashion')
    p.add_argument('--places', default='given', help='given, found, random or nothing; lead: several with commas')
    p.add_argument('--version', choices=VERSIONS, default='fixed')
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--finer', type=int, default=8)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    {'check': check, 'blocks': lambda: blocks(a), 'table': lambda: table(a), 'lead': lambda: show_lead(a)}[a.mode]()
