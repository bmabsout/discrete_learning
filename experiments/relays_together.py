"""
relays.py with another way to fit the glasses in the trial after the first division: all units together. The units are
gone through again and again, every setting evaluated for real, until a whole sweep changes nothing (relays.py stops
after 3 sweeps), and from several starts: as it is, and random settings of all units. The lowest loss plus price is kept.
Everything else, also what a run prints, is relays.py.

  python relays_together.py check                 the check of relays.py, with this way to fit (bits keep the old one)
  python relays_together.py learn --curves mirrored --language generic --branch 400 --seed 1 [--starts 8]
"""
import sys

import numpy as np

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
    m.put(z, np.arange(m.d), best[2])
    t.objective(live)
    notes.append({e[0]: e[1] for e in ends})


if __name__ == '__main__':
    starts = 8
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
    sys.argv[0] = 'relays.py'
    source = open(relays.__file__).read()
    p = source[source.index("    p = argparse.ArgumentParser()"):]
    import argparse, textwrap  # the same options as relays.py
    exec(textwrap.dedent(p), {**vars(relays), 'argparse': argparse})
    if notes and 'check' not in sys.argv:
        print('fitted together, every different end: ' + '; '.join(' '.join(f'{v:.0f} ({n} sweeps)' for v, n in e.items()) for e in notes))
