"""
Why does a larger circuit make fewer errors when the training error is already 0?

One shared circuit that reads its position (discover_sharing.py --place --price 1000), 2.5 % wrong with
8192 gates against 3.7 with 2048. Three explanations:
  A averaging: a large circuit is many small ones that vote. Test: add the votes of circuits trained apart
  B convergence: Test: 4 times the changes for the circuit of 8192 gates
  C selection: more random gates to pick from. Test: where the gates of a learned circuit come from, and
    how many of its votes are needed

`train` calls discover_sharing.learn in pieces and saves the circuit after each. A run that was stopped goes
on where it was, and a longer run goes through the same circuits as a shorter one.

Every gate is counted as one of
  start    as it was drawn before learning, and in use ever since
  recruit  drawn at random while it was not in use, then another gate chose to read it. Never changed after that
  learned  its table or a wire was chosen by the learner

  python why_size.py check
  python why_size.py train --out DIR --gates 2048 --seed 1 [--half-mirrored] [--steps 20000] [--pick 32]
  python why_size.py report --out DIR
"""
import argparse
import json
import os
import re
import time
from glob import glob

import numpy as np

from discover_sharing import Shared, alive, learn, prepare
from scaling import forward, kind

ENCODING = 'levels:16+slope:16:1,2,3+compare:16:2,3,4'
ORIGIN = 'start', 'recruit', 'learned'


def data(mirrored, seed=50, examples=4000):
    return prepare(argparse.Namespace(data=seed, examples=examples, window=8, stride=1, encoding=ENCODING, place=True, half_mirrored=mirrored, shuffled=False, half_shuffled=False, flip=0.))


def last_votes(c, A, B, T, X):
    """Votes of every gate of the last layer, added over the positions: (gates, examples)"""
    out, S = np.zeros((c.at[-1] - c.at[-2], X.shape[1]), np.int16), np.zeros((c.J, X.shape[1]), np.int16)
    V = np.zeros((c.at[-1], X.shape[1]), np.uint8)
    for p in range(X.shape[2]):
        V[:c.d] = X[:, :, p]
        forward(c.d, c.at, A, B, T, V, c.votes, S)
        out += 2 * V[c.at[-2]:].astype(np.int16) - 1
    return out


def classes(G):
    """Votes of the classes from the votes of the last gates"""
    return G.reshape(10, -1, G.shape[1]).sum(1, dtype=np.int32)


def wrong(Z, y):
    return 100 * float((Z.argmax(0) != y).mean())


def in_use(c, A, B, T, first=None):
    """Gates at work, by default for all votes, else for the last-layer gates listed in `first`"""
    live = np.zeros(c.at[-1], bool)
    if first is None:
        alive(c.d, c.at, A, B, T, c.at[-2], c.at[-1], live)
        return live[c.d:]
    live[c.at[-2] + first] = True
    for k in range(c.at[-1] - 1, c.d - 1, -1):
        if live[k]:
            q = kind(T[k - c.d])
            if q & 1:
                live[A[k - c.d]] = True
            if q & 2:
                live[B[k - c.d]] = True
    return live[c.d:]


class Origin:
    """Follows where every gate of the pattern comes from. Only gates out of use are redrawn, only gates in use are learned"""

    def __init__(self, m):
        self.m, self.of, self.changes = m, np.zeros(m.c.K, np.int8), np.zeros(m.c.K, np.int32)
        self.remember()

    def remember(self):
        m = self.m
        self.last = np.stack([m.A[m.P], m.B[m.P], m.T[m.P]])
        self.live = in_use(m.c, *self.last)

    def __call__(self, step, live):
        m = self.m
        moved = (self.last != np.stack([m.A[m.P], m.B[m.P], m.T[m.P]])).any(0)
        self.of[moved & ~self.live], self.of[moved & self.live] = 1, 2
        self.changes[moved & ~self.live] = 0
        self.changes[moved & self.live] += 1
        self.remember()


def train(X, y, Xt, yt, gates, seed, steps, pick, path=None, every=1000, depth=4):
    """Returns the circuit, its origins and one row (step, test error, changes per step, seconds) per piece"""
    rng = np.random.default_rng(seed)
    m = Shared(len(X), 10, gates // depth, depth, X.shape[2], rng)
    m.free, P = True, m.P
    done, rows, origin = 0, [], Origin(m)
    if path and os.path.exists(path + '.npz'):
        f = np.load(path + '.npz')
        for w, v in zip((m.A, m.B, m.T), f['circuit']):
            w[:] = v
        m.who[:] = 0
        rng.bit_generator.state = json.loads(str(f['rng']))
        done, rows, origin.of, origin.changes = int(f['step']), f['rows'].tolist(), f['origin'], f['changes']
        origin.remember()
    while done < steps:
        start, n = time.perf_counter(), min(every, steps - done)
        learn(m, X, y, rng, n, pick, price=1000., sharp0=1.4, sharp=1.4, together=True, resume=done > 0, inputs=.5, single=True, watch=origin)
        assert (m.who == 0).all() and all((w[:P] == w[P]).all() for w in (m.A, m.B, m.T)), 'a gate split off'
        done += n
        circuit = np.stack([m.A[P], m.B[P], m.T[P]]).astype(np.int32)
        G = last_votes(m.c, *(w.astype(np.int64) for w in circuit), Xt)
        rows.append([done, wrong(classes(G), yt), float(np.mean(m.kept)), time.perf_counter() - start])
        if path:
            np.savez_compressed(f'{path}_at{done}.npz', circuit=circuit, votes=classes(G), origin=origin.of, changes=origin.changes)
            np.savez(path + '_new.npz', circuit=circuit, rng=json.dumps(rng.bit_generator.state), step=done, rows=np.array(rows), origin=origin.of, changes=origin.changes)
            os.replace(path + '_new.npz', path + '.npz')
    return m, origin, rows


def check():
    X, y, Xt, yt = data(True, examples=300)
    m, o, rows = train(X, y, Xt, yt, 256, 3, 60, 8, every=60)
    parts, o2, _ = train(X, y, Xt, yt, 256, 3, 60, 8, every=20)
    assert all((a == b).all() for a, b in ((m.A, parts.A), (m.B, parts.B), (m.T, parts.T), (o.of, o2.of), (o.changes, o2.changes)))
    rng = np.random.default_rng(3)
    ref = Shared(len(X), 10, 64, 4, X.shape[2], rng)
    ref.free = True
    learn(ref, X, y, rng, 60, 8, price=1000., sharp0=1.4, sharp=1.4, together=True, inputs=.5, single=True)
    assert all((a == b).all() for a, b in ((m.A, ref.A), (m.B, ref.B), (m.T, ref.T)))
    print('learning in pieces gives the same circuit as in one go and as discover_sharing alone')
    circuit = [w[m.P] for w in (m.A, m.B, m.T)]
    G = last_votes(m.c, *circuit, Xt)
    assert (classes(G) == m.run(Xt)).all()
    print('votes of single gates add up to the votes of discover_sharing')
    live = in_use(m.c, *circuit)
    assert (live == in_use(m.c, *circuit, np.arange(len(G)))).all()
    assert (o.changes[o.of < 2] == 0).all() and (o.changes[o.of == 2] > 0).all()
    print('gates in use: ' + ', '.join(f'{(live & (o.of == i)).sum()} {n}' for i, n in enumerate(ORIGIN)))


def report(out, seed=50):
    names = sorted(glob(out + '/*_at*.npz'))
    runs = {}  # (mirrored, gates, pick, steps) -> seed -> file
    for f in names:
        k, g, p, s, at = re.fullmatch(r'(\w+)_g(\d+)_p(\d+)_s(\d+)_at(\d+)\.npz', os.path.basename(f)).groups()
        runs.setdefault((k, int(g), int(p), int(at)), {})[int(s)] = f
    for k in ('ordinary', 'mirrored'):
        X, y, Xt, yt = data(k == 'mirrored', seed)
        E = lambda Z: wrong(Z, yt)
        load = lambda f: np.load(f)['votes']
        print(f'\n== {k}\nA. votes of circuits trained apart, 5000 steps each')
        best = {}
        for g in (1024, 2048, 4096, 8192):
            r = runs.get((k, g, 8, 5000), {})
            if not r:
                continue
            Z = {s: load(f) for s, f in sorted(r.items())}
            single = [E(z) for z in Z.values()]
            print(f'  {g} gates alone: mean {np.mean(single):.2f} of {len(single)} ({" ".join(f"{e:.2f}" for e in single)})')
            if g == 8192:
                best[g] = list(Z.values())
            n = 2
            while n <= len(Z):
                seeds, sums = list(Z), []
                for i in range(0, len(seeds) - n + 1, n):
                    sums.append(sum(Z[s] for s in seeds[i:i + n]))
                if sums:
                    print(f'    {n} x {g}: mean {np.mean([E(z) for z in sums]):.2f} ({" ".join(f"{E(z):.2f}" for z in sums)})')
                if n * g == 8192:
                    best[g] = sums
                n *= 2
        if 8192 in best:
            for g, sums in best.items():
                if g != 8192 and sums:
                    a = np.array([[(z.argmax(0) != yt) for z in q] for q in (best[8192][:len(sums)], sums)])
                    only = [((a[0, i] & ~a[1, i]).sum(), (a[1, i] & ~a[0, i]).sum()) for i in range(len(sums))]
                    print(f'  curves only 8192 gets wrong, only {8192 // g} x {g}: ' + ', '.join(f'{u} against {v}' for u, v in only) + f' of {len(yt)}')
        print('B. test error of 8192 gates against the number of steps')
        for p in sorted({q[2] for q in runs if q[:2] == (k, 8192)}):
            at = sorted(q[3] for q in runs if q[:3] == (k, 8192, p))
            print(f'  pick {p}: ' + ', '.join(f'{t}: ' + ' '.join(f'{E(load(f)):.2f}' for _, f in sorted(runs[k, 8192, p, t].items())) for t in at))
        print('C. inside the circuits')
        for q in sorted(runs):
            if q[0] != k or q[3] < 5000 or q[3] % 5000:
                continue
            for s, f in sorted(runs[q].items())[:2]:
                f = np.load(f)
                A, B, T = (w.astype(np.int64) for w in f['circuit'])
                c = Shared(len(X), 10, q[1] // 4, 4, 1, np.random.default_rng(0)).c
                live, of, n = in_use(c, A, B, T), f['origin'], c.votes
                G = last_votes(c, A, B, T, Xt)
                assert (classes(G) == f['votes']).all()
                R, rng = G.reshape(10, n, -1), np.random.default_rng(1)
                usual = last_votes(c, A, B, T, X).mean(1).reshape(10, n, 1)  # on the training curves
                text = f'  {q[1]} gates, pick {q[2]}, {q[3]} steps, seed {s}: {E(f["votes"]):.2f} wrong; in use {live.sum()} of {len(live)}, ' + ', '.join(f'{100 * (of[live] == i).mean():.1f}% {w}' for i, w in enumerate(ORIGIN)) + f'; learned gates changed {f["changes"][live & (of == 2)].mean():.1f} times'
                for part in (2, 4):
                    size = n // part | 1
                    e = []
                    for _ in range(10):
                        some = [rng.choice(n, size, replace=False) for _ in range(10)]
                        raw = np.stack([R[j, w].sum(0, dtype=np.int32) for j, w in enumerate(some)])
                        # a gate that is nearly always on is a constant for its class. Here the constants stay as they were
                        even = np.stack([(R[j, w] - usual[j, w]).sum(0) * n / size + usual[j].sum() for j, w in enumerate(some)])
                        e.append((E(raw), E(even)))
                    (a, b), (u, v) = np.mean(e, 0), np.std(e, 0, ddof=1)
                    text += f'; {size} of {n} votes a class: {a:.2f} (sd {u:.2f}), with the average vote of every class restored {b:.2f} (sd {v:.2f})'
                sets = [np.concatenate([j * n + np.arange(n)[i::4] for j in range(10)]) for i in range(4)]
                cones = [in_use(c, A, B, T, w)[:c.at[-2] - c.d] for w in sets]
                lower = live[:c.at[-2] - c.d].sum()
                text += f'; a quarter of the votes uses {100 * np.mean([z.sum() for z in cones]) / lower:.0f}% of the lower gates'
                mine = np.array([[R[j, i, yt == j].mean() - R[j, i, yt != j].mean() for i in range(n)] for j in range(10)])
                top = np.sort(mine, 1)[:, ::-1]
                half = np.mean([(np.cumsum(t) < t.sum() / 2).sum() + 1 for t in top])
                text += f'; best tenth of the votes gives {100 * np.mean(top[:, :max(1, round(n / 10))].sum(1) / top.sum(1)):.0f}% of the signal of its class, half of it comes from {half:.0f} of {n}'
                print(text, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'train', 'report'])
    p.add_argument('--out')
    p.add_argument('--gates', type=int, default=2048)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--data', type=int, default=50, help='needs its own --out: the names of the saved circuits do not tell')
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--pick', type=int, default=8, help='changes tried per step')
    p.add_argument('--every', type=int, default=1000, help='save after this many steps')
    p.add_argument('--half-mirrored', action='store_true')
    a = p.parse_args()
    if a.mode == 'check':
        check()
    elif a.mode == 'report':
        report(a.out, a.data)
    else:
        X, y, Xt, yt = data(a.half_mirrored, a.data)
        os.makedirs(a.out, exist_ok=True)
        path = f'{a.out}/{"mirrored" if a.half_mirrored else "ordinary"}_g{a.gates}_p{a.pick}_s{a.seed}'
        m, origin, rows = train(X, y, Xt, yt, a.gates, a.seed, a.steps, a.pick, path, a.every)
        print(f'{"half mirrored" if a.half_mirrored else "in order"} | {a.gates} gates, pick {a.pick}, {rows[-1][0]:.0f} steps, seed {a.seed} | wrong: train {wrong(m.run(X), y):.2f}% test {wrong(m.run(Xt), yt):.2f}% | test after each piece {" ".join(f"{r[1]:.2f}" for r in rows)} | changes per step {" ".join(f"{r[2]:.1f}" for r in rows)} | {sum(r[3] for r in rows):.0f} s')
