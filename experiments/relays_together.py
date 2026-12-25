"""
relays.py with another way to fit the glasses in the trial after the first division: all units together. The units are
gone through again and again, every setting evaluated for real, until a whole sweep changes nothing (relays.py stops
after 3 sweeps), and from several starts: as it is, and random settings of all units. The lowest loss plus price is kept.
Everything else, also what a run prints, is relays.py.

--carry N: the middle of the trial can rank a wrong translation lowest, one that loses once all learn together. So up to N ends
of the first zone that is fitted, each different from the others in more than a quarter of the units at work, all go through the
rest of the trial with the same random numbers. The lowest loss plus price there is kept. If that is the lowest end's, the run is
the same as without the option. N = 1, the default: relays_together.py as it was.

  python relays_together.py check                 the check of relays.py, with this way to fit (bits keep the old one)
  python relays_together.py learn --curves mirrored --language generic --branch 400 --seed 1 [--starts 8] [--carry 3]
"""
import sys

import numpy as np

import known_structure as ks
import relays

SWEEPS, notes = 12, []


def sweep(t, live, z, groups, most=SWEEPS):
    """Until nothing changes: (objective, sweeps)"""
    m = t.m
    t.before = t.objective(live)
    for n in range(1, most + 1):
        start = t.before
        for g in t.rng.permutation(groups):
            r = m.group[g]
            for k in m.settings[g]:
                if (k != m.codes()[z, r]).any():
                    t.attempt(live, z, [(0, r, k)])
        if t.before > start - 1e-2:
            break
    return t.objective(live), n


def fit(t, live, z, starts, most=SWEEPS):
    m, ends = t.m, []
    t.objective(live)
    groups = np.flatnonzero(live[m.zone == z][:, m.group].any((0, 2)))
    for i in range(starts):
        if i:
            for g in groups:
                m.put(z, m.group[g], m.settings[g, t.rng.integers(len(m.settings[g]))])
        value, n = sweep(t, live, z, groups, most)
        ends.append((value, n, m.codes()[z].copy()))
    best = min(ends, key=lambda e: e[0])
    t.ends = ends, groups
    m.put(z, np.arange(m.d), best[2])
    t.objective(live)
    notes.append({e[0]: e[1] for e in ends})


def shifted(m, a, b, live):
    """Of the relays at work in both zones: share upside down exactly, and upside down but one place to the left or to the right"""
    up, code = ks.rule('upside')[0], m.codes()
    both = np.logical_and(*(live[m.zone == z][:, :m.d].any(0) for z in (a, b)))
    s, t, n = up[code[a] // 2], code[b] // 2, code[a] % 2 != code[b] % 2
    same = (relays.KIND[s] == relays.KIND[t]) & (relays.LEVEL[s] == relays.LEVEL[t]) & n
    return [(same & (relays.UNIT[t] - relays.UNIT[s] == k))[both].mean() for k in (0, -1, 1)]


def carried(ends, groups, m, most):
    """The lowest ends that differ from each other in more than a quarter of the units at work"""
    out = []
    for value, _, code in sorted(ends, key=lambda e: e[0]):
        if len(out) < most and all(np.mean([(code[m.group[g]] != c[m.group[g]]).any() for g in groups]) > .25 for _, c in out):
            out.append((value, code))
    return out


def branch(m, t, W, y, rng, steps, options, most, say):
    """relays.branch, but several ends of the first fit are carried to the end of the trial"""
    start, usual = m.state(), {**options, 'told': None}
    live = np.zeros((relays.P, m.c.at[-1]), bool)
    ks.learn_zones(m, W, y, rng, steps, 8, **usual)
    one, plain = t.objective(live), m.state()
    m.back(start)
    size = np.bincount(m.zone)
    base = size.argmax()
    m.mute, m.teacher, t.ends = m.zone != base, None, None
    ks.learn_zones(m, W, y, rng, steps // 2, 8, **{**options, 'told': m.zone.copy()})

    def join(z):
        for w in m.Z:
            w[z] = w[base]
        m.mute = m.mute & (m.zone != z)
        m.sync()
        m.run(W)
    order = [z for z in np.argsort(-size) if z != base and size[z]]
    join(order[0])
    t.fit(live, order[0])
    ends = carried(*t.ends, m, most) if t.ends else [(t.objective(live), m.codes()[order[0]].copy())]
    kept, mute, clock, seeds = m.state(), m.mute, (t.now, t.last), (rng.bit_generator.state, t.rng.bit_generator.state)
    done = []
    for i, (value, code) in enumerate(ends):
        if i:
            m.back(kept)
            m.mute, m.teacher, (t.now, t.last) = mute, None, clock
            rng.bit_generator.state, t.rng.bit_generator.state = seeds
            m.put(order[0], np.arange(m.d), code)
            m.run(W)
            t.objective(live)
        for z in order[1:]:
            join(z)
            t.fit(live, z)
        m.mute, m.teacher, t.R = None, t, m.R
        middle, fitted = t.objective(live), m.deviations(live)
        ks.learn_zones(m, W, y, rng, steps - steps // 2, 8, **usual)
        two = t.objective(live)
        done.append((two, i, m.state(), fitted, middle, rng.bit_generator.state, t.rng.bit_generator.state, t.now, t.last))
        exact, left, right = shifted(m, base, order[0], live)
        say.append(f'{value:.0f}, then {two:.0f} with {100 * exact:.0f}% exactly, {100 * left:.0f}% left, {100 * right:.0f}% right')
    best = min(done, key=lambda e: e[:2])
    m.back(plain if one <= best[0] else best[2])
    if one <= best[0]:
        best = done[0]  # its random numbers, as without the option
    _, i, _, fitted, middle, rng.bit_generator.state, t.rng.bit_generator.state, t.now, t.last = best
    m.teacher, t.R = t, m.R
    say.append('kept: ' + ('as usual' if one <= best[0] else f'end {i + 1}'))
    return f'trial: as usual {one:.0f}, largest zone first {best[0]:.0f} ({fitted} settings fitted at half time, then {middle:.0f})'


if __name__ == '__main__':
    starts, carry, say = 8, 1, []
    if '--carry' in sys.argv:
        i = sys.argv.index('--carry')
        carry = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    if '--starts' in sys.argv:
        i = sys.argv.index('--starts')
        starts = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    old = relays.Teacher.fit

    def new(t, live, z, *limits):  # limits only come from the check: one sweep, two starts
        if t.m.settings is None or not t.pick:
            return old(t, live, z, *limits)
        fit(t, live, z, *((2, 1) if limits else (starts,)))
        assert abs(t.objective(live) - min(float(x) for x in notes[-1])) < 1e-6 * t.objective(live)
    relays.Teacher.fit = new
    if carry > 1:
        relays.branch = lambda *x: branch(*x, carry, say)
        turned = relays.turned

        def also(m, a, b, live):
            say.append('at the end of the run, main zones: {:.0f}% exactly, {:.0f}% left, {:.0f}% right'.format(*(100 * x for x in shifted(m, a, b, live))))
            return turned(m, a, b, live)
        relays.turned = also
    sys.argv[0] = 'relays.py'
    source = open(relays.__file__).read()
    p = source[source.index("    p = argparse.ArgumentParser()"):]
    import argparse, textwrap  # the same options as relays.py
    exec(textwrap.dedent(p), {**vars(relays), 'argparse': argparse})
    if notes and 'check' not in sys.argv:
        print('fitted together, every different end: ' + '; '.join(' '.join(f'{v:.0f} ({n} sweeps)' for v, n in e.items()) for e in notes))
    if say and 'check' not in sys.argv:
        print('carried ends, upside down of the first zone fitted against the largest: ' + '; '.join(say))
