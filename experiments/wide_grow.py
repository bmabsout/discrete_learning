"""
Wide cells whose size is learned (wide_descent.py), with fresh numbers (root_data.py) and a separate common set
that alone picks circuits.
  cap0 > 0: at most `cap` slots in use; cap starts at cap0, rises by `grow` when the best energy on the common set
            has not improved for `wait` s, and falls back to (slots in use + grow) when a circuit that is at least
            as good uses fewer. cap0 = 0: no cap (plain fixed K).
  starts > 1: successive halving. `starts` independent runs share the time in rounds; after each round the better
            half on the common set (energy = loss + price * description) goes on, until one is left.
  reheat=s, heat2=x: after a share s of the time, a second anneal from heat2 down to 0 (over 80% of the rest).
  init=circuit.npz: every start begins from this circuit (same K and votes).
  module=N: every N steps also one module move (demand_module.py); mrand=1: the module drawn at random (control).
  python wide_grow.py NAME K=96 votes=5 cap0=16 starts=6 seconds=360 seed=900 save=x.npz
"""
import sys, time
import numpy as np
import root_data as rdat
from wide_descent import Wide, step
import demand_module as dm
O = dict(seed=1, K=96, votes=5, pick=16, wires=32, heat=1., ratio=.5, price=.2, seconds=360., top=6, per=64, cper=512,
         every=30., judge=10., inputs=.5, fresh=64, both=4, cap0=0, grow=4, wait=30., starts=1, module=0, mrand=0, beam=12, init='', reheat=0., heat2=.2, save='', say=0)


class Member:
    def __init__(m, s, c, rng):
        m.c, m.rng, m.best, m.kept, m.e_at = c, rng, np.inf, [w.copy() for w in c], 0.
        m.steps = m.changes = 0; m.cap = 0; m.caps = []; m.stats = {}


def run(name, p):
    K, votes = p['K'], p['votes']; rng0 = np.random.default_rng(p['seed'])
    common = rdat.draw(name, p['top'], p['cper'], np.random.default_rng(p['seed'] + 10 ** 6))
    c0 = Wide(name, common, K, votes); unit = p['price'] * (2 * np.log(c0.codes) + np.log(16))
    energy = lambda c: c0.loss(c) + unit * c0.used(c).sum()
    n = p['starts']; members = []
    for z in range(n):
        rng = np.random.default_rng([p['seed'], z]); s = Wide(name, rdat.draw(name, p['top'], p['per'], rng), K, votes); s.inputs = p['inputs']
        start = [np.atleast_2d(np.load(p['init'])[q]).astype(np.int64).copy() for q in 'ABT'] if p['init'] else s.random(rng)
        m = Member(s, start, rng); m.s = s; m.cap = p['cap0']; m.last = 0.; members.append(m)
    # rounds of successive halving: equal time per round, so a round with fewer members gives each more time
    rounds = []; k = n
    while True:
        rounds.append(k)
        if k == 1: break
        k = (k + 1) // 2
    per_round = p['seconds'] / len(rounds); clock = 0.  # clock: time spent, for the heat schedule
    for live in rounds:
        members = members[:live]
        for m in members:
            t = time.time(); budget = per_round / live; judged = 0.
            while time.time() - t < budget:
                spent = clock + (time.time() - t) * live  # progress of the whole run
                T1 = p['seconds'] * (p['reheat'] or 1.)  # first anneal: heat -> 0 over 80% of [0, T1]
                if spent < T1: h = p['heat'] * max(0., 1 - spent / T1 / .8)
                else: h = p['heat2'] * max(0., 1 - (spent - T1) / (p['seconds'] - T1) / .8)  # second, low anneal
                _, k = step(m.s, m.c, m.rng, p['pick'], p['wires'], h, p['ratio'], 0, p['fresh'], p['both'], 0., m.cap); m.steps += 1; m.changes += k
                if p['module'] and m.steps % p['module'] == 0:  # a module built from the demand (or drawn at random)
                    m.changes += dm.try_module(m.s, m.c, m.rng, h, m.cap, 'random' if p['mrand'] else 'demand', m.stats, p['beam'])
                now = time.time() - t
                if now - judged > p['judge'] / live or now >= budget:
                    judged = now; e = energy(m.c); u = int(c0.used(m.c).sum())
                    if e < m.best - 1e-9:
                        m.best = e; m.kept = [w.copy() for w in m.c]; m.e_at = spent
                    if m.cap:
                        if e <= m.best + 1e-9 and u + p['grow'] < m.cap: m.cap = max(p['cap0'], u + p['grow'])  # shorter and as good
                        elif spent - m.e_at > p['wait']: m.cap += p['grow']; m.e_at = spent  # stalled: allow more
                        m.caps.append(m.cap)
                if spent - m.last > p['every']:
                    m.last = spent; m.s = Wide(name, rdat.draw(name, p['top'], p['per'], m.rng), K, votes); m.s.inputs = p['inputs']
            if p['say']: print(f'  round of {live}: member best {m.best:.0f} used {int(c0.used(m.kept).sum())} cap {m.cap} steps {m.steps}', flush=True)
        clock += per_round
        members.sort(key=lambda m: m.best)
    m = members[0]
    info = dict(total=m.best, used=int(c0.used(m.kept).sum()), wrong_common=c0.wrong(m.kept), steps=m.steps, changes=m.changes,
                cap_last=m.cap, cap_max=max(m.caps) if m.caps else 0, rounds=rounds,
                modules=dict(proposed=m.stats.get('proposed'), accepted=m.stats.get('accepted'), alive_end=dm.alive(c0, m.kept, m.stats)) if p['module'] else None)
    if p['save']: np.savez(p['save'], A=m.kept[0], B=m.kept[1], T=m.kept[2], votes=votes, own=0, top=p['top'])
    return m.kept, info


if __name__ == '__main__':
    for x in sys.argv[2:]: k, v = x.split('='); O[k] = type(O[k])(v)
    c, info = run(sys.argv[1], O); print(sys.argv[1], O, info, flush=True)
