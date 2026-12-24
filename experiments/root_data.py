"""
B: training data that can't be memorized. The examples of several lengths (2 to `top` rows, so up to
2*top bits) side by side, `per` fresh random numbers per length, drawn again every `every` seconds.
The kept circuit is the one with the lowest loss + description on one common set (drawn once, the
same lengths). Otherwise the search of repeat_exchange.py. Nothing here is specific to one task.

  python root_data.py NAME key=value ...          # this method
  python root_data.py NAME old=1 key=value ...    # repeat_exchange.py as it is, on one draw of the same data
  python root_data.py NAME protect=8 K=48 ...     # with 8 protected slots (protected_descent.py)
"""
import sys, time
import numpy as np
import repeat_exchange as rx
from pair_descent import rd, table
from concurrent.futures import ThreadPoolExecutor
O = dict(seed=1, R=8, K=24, sharp=1., pair=.5, price=.2, lo=5., hi=30., sweeps=10, seconds=60., many=12, cap=1024, threads=4,
         mode=1, top=6, per=512, every=30., grow=1, wait=10, save='', say=1, old=0, protect=0)


def draw(name, top, per, rng):
    return [(n, *rd.data(name, n, per, rng)) for n in range(2, top + 1)]


def run(name, p):
    K, R = p['K'], p['R']; L = table(5, p['sharp']); rng = np.random.default_rng(p['seed'])
    common = draw(name, p['top'], p['per'], np.random.default_rng(p['seed'] + 10 ** 6))
    parts = draw(name, p['top'], p['per'], rng)
    if p['old']:  # repeat_exchange.py unchanged, its training data replaced by this one draw
        rx.data = lambda *a: parts
        q = dict(rx.O); q.update({k: v for k, v in p.items() if k in rx.O}); q['save'] = ''
        kept, info = rx.run(name, q)
    else:
        stage = 1 if p['grow'] else len(parts)
        if p['protect']:  # what cells pass on is a majority of 3 copies (protected_descent.py)
            from protected_descent import PSet
            make = lambda ps: PSet(name, ps, K, 5, p['mode'], p['protect'])
        else:
            make = lambda ps: rx.Set(name, ps, K, 5, p['mode'])
        s = make(parts[:stage]); c0 = make(common)
        unit = lambda st: p['price'] * (2 * np.log(st.codes) + np.log(16))
        heat = np.geomspace(p['lo'], p['hi'], R); cs = [s.random(rng) for _ in range(R)]; lo = np.zeros(R); u = np.zeros(R); good = 0
        t = time.time(); t0 = t; last = t; r = 0; sweeps = 0; nxt = .125; bestE = np.inf; kept = None; draws = 1
        with ThreadPoolExecutor(p['threads']) as ex:
            while time.time() - t < p['seconds']:
                sd = rng.integers(1 << 30, size=R)
                def one(i): lo[i], u[i], _ = s.climb(int(sd[i]), L, cs[i], p['price'], p['price'], heat[i], heat[i], p['sweeps'], p['many'], p['pair'], p['cap'], 0, 0., 0.)
                list(ex.map(one, range(R))); sweeps += R * p['sweeps']; E = lo + unit(s) * u
                i = int(E.argmin()); good += stage < len(parts) and s.wrong(cs[i]) == 0
                if stage < len(parts) and (good >= p['wait'] or time.time() - t0 > p['seconds'] / 2 / len(parts)):
                    stage += 1; good = 0; t0 = time.time(); s = make(parts[:stage])
                    if p['say']: print(f'  {time.time() - t:.0f}s lengths {[q[0] for q in parts[:stage]]}', flush=True)
                    continue
                if stage == len(parts):
                    e = c0.probe(L, cs[i], 0, 0)[0] + unit(c0) * u[i]  # the kept circuit is judged on the common set
                    if e < bestE: bestE = e; kept = [w.copy() for w in cs[i]]; keptu = u[i]
                for j in range(r % 2, R - 1, 2):
                    if np.log(rng.random()) < (E[j] - E[j + 1]) * (1 / heat[j] - 1 / heat[j + 1]):
                        cs[j], cs[j + 1] = cs[j + 1], cs[j]
                        for w in (lo, u, E): w[[j, j + 1]] = w[[j + 1, j]]
                r += 1
                if time.time() - last > p['every']:  # fresh numbers
                    last = time.time(); parts = draw(name, p['top'], p['per'], rng); s = make(parts[:stage]); draws += 1
                if p['say'] and (time.time() - t) / p['seconds'] > nxt:
                    nxt += .125; print(f'  {time.time() - t:.0f}s {sweeps} sweeps, {draws} draws | loss', lo.astype(int), 'slots', u.astype(int), f'| kept: total on the common set {bestE:.0f}', flush=True)
        info = dict(total=bestE, slots=keptu if kept else None, sweeps=sweeps, draws=draws, seconds=time.time() - t)
    if p['save']: np.savez(p['save'], A=kept[0], B=kept[1], T=kept[2])
    return kept, info


if __name__ == '__main__':
    for x in sys.argv[2:]: k, v = x.split('='); O[k] = type(O[k])(v)
    c, info = run(sys.argv[1], O); print(sys.argv[1], O, info, flush=True)
