"""
Search with wide repeated cells (wide_descent.py): K two-input gates per cell, `votes` per output bit
(default K / 8, odd). Data as root_data.py (fresh numbers of lengths 2..top rows side by side, drawn again every
`every` s; the kept circuit is the one with the lowest loss + price * description on one common set) or, with
data=fixed, repeat_exchange.py's training data (mult=4: four times as many numbers). own=1: every cell its own gates, one length (top rows), and
numbers of the common set are never trained on (held out).
  python wide_search.py NAME K=96 seconds=600 seed=53 save=x.npz
"""
import sys, time
import numpy as np
import repeat_exchange as rx, root_data as rdat, population_descent as popd
from pair_descent import rd
from wide_descent import Wide, step
O = dict(seed=1, K=96, votes=0, pick=16, wires=32, heat=1., ratio=.5, single=0, sharp=1., price=.2, seconds=60., top=6, per=512,
         every=30., data='fresh', own=0, judge=20., inputs=.5, fresh=0, both=0, priced=0, mult=1, cper=0, save='', say=1)


def held_out(name, n, count, rng, banned):
    """fresh numbers of n rows, none of them in `banned` (for own=1)"""
    X, Y = rd.data(name, n, 4 * count, rng); W = n + 2
    a = sum(X[1 + 2 * (2 * i * W + j)].astype(np.int64) << (2 * (n - 1 - i) + j) for i in range(n) for j in range(2))
    keep = np.flatnonzero(~np.isin(a, banned))[:count]
    return X[:, keep], Y[:, keep]


def run(name, p):
    K = p['K']; votes = p['votes'] or (K // 8) | 1; rng = np.random.default_rng(p['seed'])
    if p['data'] == 'fresh':
        if p['own']:
            n = p['top']; Xc, Yc = rd.data(name, n, p['per'], np.random.default_rng(p['seed'] + 10 ** 6)); W = n + 2
            banned = sum(Xc[1 + 2 * (2 * i * W + j)].astype(np.int64) << (2 * (n - 1 - i) + j) for i in range(n) for j in range(2))
            common = [(n, Xc, Yc)]; draw = lambda: [(n, *held_out(name, n, p['per'], rng, banned))]
        else:
            common = rdat.draw(name, p['top'], p['cper'] or p['per'], np.random.default_rng(p['seed'] + 10 ** 6)); draw = lambda: rdat.draw(name, p['top'], p['per'], rng)
    else:
        nn = 4 if name in (rd.ROOT, rd.GRID) else 12
        common = sorted(rx.data(name, nn, p['mult'] * popd.TUNED[name][0], rng, 1), key=lambda q: q[0]); draw = lambda: common
    parts = draw()
    made = np.zeros(3, np.int64)
    def make(ps, pat=None):
        w = Wide(name, ps, K, votes, pat, p['sharp']); w.inputs = p['inputs']; w.made = made; return w
    s = make(parts)
    if p['own']:
        pat = np.arange(s.M, dtype=np.int64); make0 = make; make = lambda ps: make0(ps, pat); s = make(parts)
    c0 = make(common); P = s.M if p['own'] else 1
    c = s.random(rng, P); unit = p['price'] * (2 * np.log(s.codes) + np.log(16))
    t = time.time(); last = t; judged = t; steps = 0; kept_n = 0; best = np.inf; kept = None; nxt = .125; draws = 1
    while time.time() - t < p['seconds']:
        f = (time.time() - t) / p['seconds']; h = p['heat'] * max(0., 1 - f / .8)
        lo, k = step(s, c, rng, p['pick'], p['wires'], h, p['ratio'], p['single'], p['fresh'], p['both'], unit if p['priced'] else 0.); steps += 1; kept_n += k
        if time.time() - judged > p['judge'] or time.time() - t >= p['seconds']:
            judged = time.time(); e = c0.loss(c) + unit * c0.used(c).sum()
            if e < best: best = e; kept = [w.copy() for w in c]
        if p['data'] == 'fresh' and time.time() - last > p['every']:
            last = time.time(); s = make(draw()); draws += 1
        if p['say'] and f > nxt:
            nxt += .125; w = s.wrong(c)
            print(f'  {time.time() - t:.0f}s {steps} steps, {kept_n} changes, {draws} draws | train loss {lo:.0f}, wrong {100 * w[0]:.1f}% numbers {100 * w[1]:.1f}% bits | used {c0.used(c).sum()} | kept: total {best:.0f}', flush=True)
    e = c0.loss(c) + unit * c0.used(c).sum()
    if e < best: best = e; kept = [w.copy() for w in c]
    info = dict(made_fresh_both_other=made.tolist(), total=best, used=int(c0.used(kept).sum()), wrong_common=c0.wrong(kept), steps=steps, changes=kept_n, draws=draws, seconds=time.time() - t)
    if p['save']: np.savez(p['save'], A=kept[0], B=kept[1], T=kept[2], votes=votes, own=p['own'], top=p['top'], **({'held': banned} if p['own'] else {}))
    return kept, info


if __name__ == '__main__':
    for x in sys.argv[2:]: k, v = x.split('='); O[k] = type(O[k])(v)
    c, info = run(sys.argv[1], O); print(sys.argv[1], O, info, flush=True)
