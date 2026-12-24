"""
Search with three-input gates (triple_descent.c) or two-input gates (pair_descent.c), with replica exchange
as in repeat_exchange.py. Nothing here is specific to one task.
  data=fresh: root_data.py's data (lengths 2..top rows side by side, `per` fresh numbers each, drawn again
              every `every` s; the kept circuit is judged on one common set)
  data=fixed: repeat_exchange.py's training data (one draw, examples as tuned); kept on the training data
  python gate3_search.py NAME gates=3 K=24 data=fresh seconds=1200 seed=904 save=x.npz
"""
import sys, time
import numpy as np
import repeat_exchange as rx, root_data as rdat, population_descent as popd
from pair_descent import rd, table
from triple_descent import Set3
from concurrent.futures import ThreadPoolExecutor
O = dict(seed=1, R=8, K=24, gates=3, sharp=1., pair=.5, price=.2, lo=5., hi=30., sweeps=4, seconds=60., many=12, T=12, cap=1024, threads=1,
         mode=1, top=6, per=512, every=30., grow=1, wait=10, data='fresh', save='', say=1)


def run(name, p):
    K, R = p['K'], p['R']; L = table(5, p['sharp']); rng = np.random.default_rng(p['seed'])
    if p['data'] == 'fresh':
        common = rdat.draw(name, p['top'], p['per'], np.random.default_rng(p['seed'] + 10 ** 6)); parts = rdat.draw(name, p['top'], p['per'], rng)
    else:
        n = 4 if name in (rd.ROOT, rd.GRID) else 12
        parts = sorted(rx.data(name, n, popd.TUNED[name][0], rng, 1), key=lambda q: q[0]); common = parts
    if p['gates'] == 3:
        make = lambda ps: Set3(name, ps, K, 5, p['mode']); unit = lambda st: p['price'] * st.nats()
        def step(st, seed, c, h): return st.climb(seed, L, c, unit(st), h, p['sweeps'], p['many'], p['T'], p['cap'])
    else:
        make = lambda ps: rx.Set(name, ps, K, 5, p['mode']); unit = lambda st: p['price'] * (2 * np.log(st.codes) + np.log(16))
        def step(st, seed, c, h): lo, u, _ = st.climb(seed, L, c, p['price'], p['price'], h, h, p['sweeps'], p['many'], p['pair'], p['cap'], 0, 0., 0.); return lo, u
    stage = 1 if p['grow'] else len(parts); s = make(parts[:stage]); c0 = make(common)
    heat = np.geomspace(p['lo'], p['hi'], R); cs = [s.random(rng) for _ in range(R)]; lo = np.zeros(R); u = np.zeros(R); good = 0
    t = time.time(); t0 = t; last = t; r = 0; sweeps = 0; nxt = .125; bestE = np.inf; kept = None; draws = 1
    with ThreadPoolExecutor(p['threads']) as ex:
        while time.time() - t < p['seconds']:
            sd = rng.integers(1 << 30, size=R)
            def one(i): lo[i], u[i] = step(s, int(sd[i]), cs[i], heat[i])
            list(ex.map(one, range(R))); sweeps += R * p['sweeps']; E = lo + unit(s) * u
            i = int(E.argmin()); good += stage < len(parts) and s.wrong(cs[i]) == 0
            if stage < len(parts) and (good >= p['wait'] or time.time() - t0 > p['seconds'] / 2 / len(parts)):
                stage += 1; good = 0; t0 = time.time(); s = make(parts[:stage])
                if p['say']: print(f'  {time.time() - t:.0f}s lengths {[q[0] for q in parts[:stage]]}', flush=True)
                continue
            if stage == len(parts):
                e = (c0.probe(L, cs[i])[0] if p['gates'] == 3 else c0.probe(L, cs[i], 0, 0)[0]) + unit(c0) * u[i]
                if e < bestE: bestE = e; kept = [w.copy() for w in cs[i]]; keptu = u[i]
            for j in range(r % 2, R - 1, 2):
                if np.log(rng.random()) < (E[j] - E[j + 1]) * (1 / heat[j] - 1 / heat[j + 1]):
                    cs[j], cs[j + 1] = cs[j + 1], cs[j]
                    for w in (lo, u, E): w[[j, j + 1]] = w[[j + 1, j]]
            r += 1
            if p['data'] == 'fresh' and time.time() - last > p['every']:
                last = time.time(); parts = rdat.draw(name, p['top'], p['per'], rng); s = make(parts[:stage]); draws += 1
            if p['say'] and (time.time() - t) / p['seconds'] > nxt:
                nxt += .125; print(f'  {time.time() - t:.0f}s {sweeps} sweeps, {draws} draws | loss', lo.astype(int), 'slots', u.astype(int), f'| kept: total {bestE:.0f}', flush=True)
    info = dict(total=bestE, slots=keptu if kept else None, sweeps=sweeps, draws=draws, seconds=time.time() - t)
    if p['save']:
        z = dict(A=kept[0], B=kept[1], T=kept[-1]) if p['gates'] == 2 else dict(A=kept[0], B=kept[1], C=kept[2], T=kept[3])
        np.savez(p['save'], **z)
    return kept, info


if __name__ == '__main__':
    for x in sys.argv[2:]: k, v = x.split('='); O[k] = type(O[k])(v)
    c, info = run(sys.argv[1], O); print(sys.argv[1], O, info, flush=True)
