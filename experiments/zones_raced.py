"""
zones_online.py with a second court. Its judge sees only what the FIRST change of a gate is worth; a cut whose worth is made of many small
steps stays undecided there. So a cut whose z has stayed between `low` and `sure` for `wait` blocks is raced:
  race    `copies` copies of the circuit get the division, as many do not. All learn `long` steps on the curves known now, each with its own
          draws, then predict the next `trial` blocks of new curves without learning. Meanwhile the circuit itself learns on as always
  accept  if mean nats of the copies without - mean of those with it > code + the standard error of this difference between copies
The circuit itself then gets the division; the copies are thrown away. A cut that the first judge accepts during a race ends the race,
a zone that lost a race may race again after `rest` blocks.

  python zones_raced.py check
  python zones_raced.py run --task three --data 7 --seed 1
"""
import argparse
import time

import numpy as np

import prequential as q  # first: it finds the folder of the others
import known_structure as ks
from zones_online import judge, shifts, copy, learn, P, J


def verdict(without, within, code):
    """(saved, standard error between copies, accept?) from the nats of every copy"""
    without, within = np.array(without), np.array(within)
    saved = without.mean() - within.mean()
    error = (without.var(ddof=1) / len(without) + within.var(ddof=1) / len(within)) ** .5
    return saved, error, saved > code + error


def run(a):
    begin = time.perf_counter()
    W, y, Wt, yt, region = q.prepare(a)
    rng, G, log = np.random.default_rng(a.seed), np.zeros((P, P)), []
    m = ks.Zones(len(W), J, a.gates // 4, 4, rng, 5)
    learn(m, W[:, :a.begin], y[:a.begin], rng, a.steps0, G, a.pick)
    unit, mix, total = 1 / (m.c.votes * P) ** .5, q.Mixture(), a.begin * np.log(J)
    S, late, spent, raced = {}, 0., 0., 0.
    race, between, rest, races, wins = None, {}, {}, 0, 0
    for n in range(a.begin, a.examples, a.block):
        end = n + a.block
        paid = mix.pay(m.run(W[:, n:end]) * unit, y[n:end]).sum()
        total += paid
        late += paid * (n >= a.examples // 2)
        t = time.perf_counter()
        cuts = {}
        if m.R < m.most:
            for z in range(m.R):
                if (m.zone == z).sum() >= 6:
                    cuts[z] = ks.divide(G, np.flatnonzero(m.zone == z))[0]
        found = judge(m, W[:, :n], y[:n], W[:, n:end], y[n:end], cuts, np.random.default_rng([a.seed, n, 7]), a.many, a.wires)
        found.update(shifts(m, W[:, n:end], y[n:end]))
        for u in range(m.R):  # zones without any difference have shown nothing
            for v in range(u + 1, m.R):
                found.setdefault(('join', u, v), np.zeros(a.block))
        for k, x in found.items():
            s = S.setdefault(k, [0., 0., 0])
            s[0], s[1], s[2] = s[0] + x.sum(), s[1] + len(x) * x.var(), s[2] + 1
        z = {k: s[0] / (s[1] + 1e-9) ** .5 for k, s in S.items()}
        zone, what = m.zone.copy(), None
        joins = [(v, k) for k, v in z.items() if k[0] == 'join' and v < -a.sure]
        moves = [(v, k) for k, v in z.items() if k[0] == 'move' and v > a.sure]
        splits = [(v, k) for k, v in z.items() if k[0] == 'cut' and v > a.sure and k[1] in cuts]
        if joins:
            v, what = min(joins)
            zone[zone == what[2]] = what[1]
        elif moves:  # all of them at once, each position to the zone that serves it best
            target = {}
            for v, k in sorted(moves):
                target[k[1]] = k[2]
            for p, to in target.items():
                zone[p] = to
            v, what = max(moves)[0], ('move', *target)
        elif splits:
            v, what = max(splits)
            zone[cuts[what[1]]] = m.R
        spent += time.perf_counter() - t
        t = time.perf_counter()
        if race and not what:
            for c, own, nats in race['copies']:
                nats.append(own.pay(c.run(W[:, n:end]) * unit, y[n:end]).sum())
            if len(race['copies'][0][2]) == a.trial:
                nats = [sum(c[2]) for c in race['copies']]
                saved, error, good = verdict(nats[:a.copies], nats[a.copies:], a.code)
                log.append(f'{end} race {ks.by_first(race["zone"])} made at {race["at"]} saved {saved:.1f} +- {error:.1f} {"YES" if good else "no"} agree {ks.rand_index(race["zone"], region):.2f}')
                if good:
                    v, what, zone, wins = saved, ('raced', race['cut']), race['zone'].copy(), wins + 1
                else:
                    rest[race['cut']] = end + a.rest * a.block
                race = None
        raced += time.perf_counter() - t
        if what and (zone != m.zone).any():
            if race:
                log.append(f'{end} race made at {race["at"]} left')
            m = copy(m, zone)
            G[:] = 0
            S = {} if what[0] != 'move' else {k: s for k, s in S.items() if k[0] == 'join'}
            race, between, rest = None, {}, {}
            log.append(f'{end} {" ".join(map(str, what))} z {v:.1f} {ks.by_first(m.zone)} agree {ks.rand_index(m.zone, region):.2f}')
        t = time.perf_counter()
        for k in cuts:
            between[k] = between.get(k, 0) + 1 if ('cut', k) in S and a.low < z['cut', k] <= a.sure else 0
        ready = [(z['cut', k], k) for k in cuts if ('cut', k) in S and between.get(k, 0) >= a.wait and end >= rest.get(k, 0)]
        if a.copies and not race and ready and end + a.trial * a.block < a.examples:
            _, k = max(ready)
            zone = m.zone.copy()
            zone[cuts[k]] = m.R
            race = dict(zone=zone, cut=k, at=end, copies=[])
            for i in range(2 * a.copies):
                c, own = copy(m, zone if i >= a.copies else None), q.Mixture()
                own.w = mix.w.copy()
                learn(c, W[:, :end], y[:end], np.random.default_rng([a.seed, end, i, 11]), a.long, None, a.pick)
                race['copies'].append((c, own, []))
            races += 1
        raced += time.perf_counter() - t
        learn(m, W[:, :end], y[:end], rng, a.steps, G, a.pick)
    test = 100 * float((m.run(Wt).argmax(0) != yt).mean())
    print(f'{a.task} zones_raced data {a.data} seed {a.seed} block {a.block} steps {a.steps0}+{a.steps} gates {a.gates} sure {a.sure:g} low {a.low:g} wait {a.wait} long {a.long} copies {a.copies} trial {a.trial} code {a.code:g}', f'paid {total:.0f} test {test:.1f} zones {len(np.unique(m.zone))} agree {ks.rand_index(m.zone, region):.2f} late {late:.0f} races {races} won {wins}', f'true {ks.by_first(region)} end {ks.by_first(m.zone)}', *log, f'judging {spent:.0f} racing {raced:.0f} of {time.perf_counter() - begin:.0f} s', sep=' | ', flush=True)


def check():
    saved, error, good = verdict([100, 104, 96, 100], [80, 84, 76, 80], 10.5)
    assert saved == 20 and abs(error - (2 * (32 / 3) / 4) ** .5) < 1e-9 and good
    assert not verdict([100, 104, 96, 100], [88, 92, 84, 88], 10.5)[2] and not verdict([100, 140, 60, 100], [80, 120, 40, 80], 10.5)[2]
    # without races everything is as in zones_online.py; a race leaves the circuit itself alone
    import contextlib
    import io
    import zones_online
    lines = []
    base = dict(task='three', data=7, seed=1, order=1, examples=700, begin=200, block=100, steps0=60, steps=10, sure=3., many=64, wires=32, gates=256, pick=8, show=0)
    for f, extra in ((zones_online.run, {}), (run, dict(copies=0)), (run, dict(copies=2, low=-99., code=1e9))):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            f(argparse.Namespace(**{**dict(low=1., wait=1, long=10, copies=4, trial=2, code=10.5, rest=1), **base, **extra}))
        lines.append(out.getvalue())
    word = lambda s: (s.split(" | ")[1].split(" races")[0], s.split(" | ")[2])
    assert word(lines[0]) == word(lines[1]) == word(lines[2]) and ' race ' in lines[2] and ' race ' not in lines[1], lines
    print('the rule counts as by hand, without races all is as in zones_online.py, races that lose change nothing')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'run'])
    p.add_argument('--task', default='three', choices=['one', 'border', 'three', 'aba', 'detail'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--seed', type=int, default=1, help='of the order, the circuit and the borders')
    p.add_argument('--examples', type=int, default=2000)
    p.add_argument('--begin', type=int, default=200)
    p.add_argument('--block', type=int, default=100)
    p.add_argument('--steps0', type=int, default=300)
    p.add_argument('--steps', type=int, default=60)
    p.add_argument('--sure', type=float, default=3.)
    p.add_argument('--low', type=float, default=1., help='from this z on a cut may be raced')
    p.add_argument('--wait', type=int, default=3, help='blocks that z must have stayed between low and sure')
    p.add_argument('--long', type=int, default=160, help='steps that the copies learn')
    p.add_argument('--copies', type=int, default=4, help='with and as many without the division; 0: no races')
    p.add_argument('--trial', type=int, default=4, help='blocks of new curves that judge a race')
    p.add_argument('--code', type=float, default=10.5, help='nats that a new zone must save besides')
    p.add_argument('--rest', type=int, default=4, help='blocks before a zone races again')
    p.add_argument('--many', type=int, default=256)
    p.add_argument('--wires', type=int, default=128, help='new wires that a judged change may choose from')
    p.add_argument('--gates', type=int, default=1024)
    p.add_argument('--pick', type=int, default=8)
    a = p.parse_args()
    a.order = a.seed
    check() if a.mode == 'check' else run(a)
