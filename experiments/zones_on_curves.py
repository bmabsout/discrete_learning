"""
One division of the positions for all gates (class Zones of known_structure.py) on the real curves, with the bits
and the recipe of the main learner (discover_sharing.py): 2048 gates, windows of 8, 5000 steps, one by one, sharpness 1.4.

  ordinary   the curves as they are
  mirrored   the numbers from place 20 on upside down
  scrambled  the 40 places in a random order, the same for all curves
  aba        the numbers 13:27 upside down

METHODS. zones: known_structure.learn_zones. whole: the same code, but the positions are never divided.
learned, place: discover_sharing.learn, with gates that split off, or one circuit that can read its position.

WHAT STAYS DIFFERENT between learn_zones and learn, once the options are equal
  - learn takes the wires to keep from the common version only (and for a position on its own from that position),
    learn_zones offers every zone the kept and the other wires of all zones. With one zone this is the same.
  - learn charges for every position that deviates, learn_zones once for a version, and P ln(zones) for the division.
  - learn_zones divides on evidence, and tries `tries` positions per step in another zone.
  - the random numbers are drawn in another order, so equal seeds are not equal runs.
The same in both: candidate wires, how gates are picked and refilled, the steps tried together and then one by one, the
limit for keeping a step, sharpness, the free first version.

  python zones_on_curves.py check
  python zones_on_curves.py learn --curves mirrored --method zones --price .3 --seed 1
"""
import argparse
import time

import numpy as np

import discover_sharing as ds
import known_structure as ks
from input_bits import curves, encode, window_bits
from shared_scaling import softmax

P, PLACES = ks.P, 40
BORDERS = {'ordinary': [], 'mirrored': [20], 'aba': [13, 27], 'scrambled': list(range(1, PLACES))}


def aba_bits(examples, data, part=slice(13, 27)):
    """As discover_sharing.prepare with --half-mirrored, for any part of the curve"""
    x, y, xt, yt = curves(examples, data)
    x[:, part], xt[:, part] = -x[:, part], -xt[:, part]
    W, Wt = (window_bits(b, ks.WINDOW, 1)[0] for b in encode(ks.ENCODING, x, (x, xt)))
    return W.reshape(len(W), -1, P), y, Wt.reshape(len(Wt), -1, P), yt


def bits(kind, examples, data, place=False):
    if kind == 'aba':
        W, y, Wt, yt = aba_bits(examples, data)
        if place:  # bit t: the window is at position t + 1 or later
            after = (np.arange(P) > np.arange(P - 1)[:, None]).astype(np.uint8)
            W, Wt = (np.concatenate([w, np.broadcast_to(after[:, None], (P - 1, w.shape[1], P))]) for w in (W, Wt))
    else:
        W, y, Wt, yt = ds.prepare(argparse.Namespace(examples=examples, data=data, window=ks.WINDOW, stride=1, encoding=ks.ENCODING, flip=0., half_shuffled=False,
                                                     shuffled=kind == 'scrambled', half_mirrored=kind == 'mirrored', place=place))
    assert W.shape[2] == P
    return np.ascontiguousarray(W), y, np.ascontiguousarray(Wt), yt


def truth(kind):
    """Region of every window, -1 where it crosses a border"""
    region = np.array([sum(b <= p for b in BORDERS[kind]) for p in range(P)])
    cross = np.array([any(p < b < p + ks.WINDOW for b in BORDERS[kind]) for p in range(P)])
    if kind == 'aba':
        region %= 2
    return np.where(cross, -1, region)


def picture(region):
    return ''.join('.' if r < 0 else 'AB'[r] for r in region)


def run(a):
    W, y, Wt, yt = bits(a.curves, a.examples, a.data, a.method == 'place')
    rng, start, log = np.random.default_rng(a.seed), time.perf_counter(), []
    if a.method in ('zones', 'whole'):
        m = ks.Zones(len(W), 10, a.gates // 4, 4, rng, a.zones if a.method == 'zones' else 1)
        live = ks.learn_zones(m, W, y, rng, a.steps, a.pick, price=a.price, inputs=.5, tries=a.tries, sure=a.sure, worth=a.worth, sharp0=1.4, sharp=1.4, log=log)
    else:
        m = ds.Shared(len(W), 10, a.gates // 4, 4, P, rng)
        m.free = True
        m.may[:] = a.method == 'learned'
        live = ds.learn(m, W, y, rng, a.steps, a.pick, price=a.price, sharp0=1.4, sharp=1.4, together=True, inputs=.5, single=True)
    seconds = time.perf_counter() - start
    train, test = (100 * float((m.run(x).argmax(0) != z).mean()) for x, z in ((W, y), (Wt, yt)))
    loss = softmax(m.run(W), y, np.float32(1 / (m.c.votes * P) ** .5), np.zeros((10, len(y)), np.float32))
    v = ks.versions(m, live)
    count = np.array([len(np.unique(x[x >= 0])) for x in v.T])
    out = [f'{a.curves}, {a.method}, price {a.price:g} | seed {a.seed} | wrong: train {train:.1f}% test {test:.1f}% | loss {loss:.0f} | description {m.description(live):.0f} nats',
           f'gates {(count > 0).sum()}, split {(count > 1).sum()}, different gates {count.sum()}, at work per position {live[:, m.c.d:].sum(1).mean():.0f}']
    if a.method == 'zones':
        region = truth(a.curves)
        clear = region >= 0
        out.append(f'zones {len(np.unique(m.zone))} ' + ks.by_first(m.zone))
        if len(np.unique(region[clear])) > 1:
            out[-1] += f', true {picture(region)}, agree {ks.rand_index(m.zone[clear], region[clear]):.2f} without the windows that cross'
        for s, _, z, what in log:
            if what == 'DIVIDED':
                last = [w for t, _, _, w in log if t == s and w != 'DIVIDED']
                out.append(f'step {s} divided {ks.by_first(z)}' + (f' ({"; ".join(last)})' if last else ''))
        end = [w for t, _, _, w in log if t == max((s for s, *_ in log), default=0) and w != 'DIVIDED']
        out.append('last evidence: ' + ('; '.join(end) or 'none'))
    print(' | '.join(out) + f' | {seconds:.0f} s', flush=True)


# ---------------------------------------------------------------- check

def plain(m, X, y, scale):
    """Loss and nats of the circuit that m.Z and m.zone describe, by simple means, using nothing that is stored"""
    c, votes, use = m.c, np.zeros((10, X.shape[1])), {}
    for p in range(P):
        A, B, T = (w[m.zone[p]] for w in m.Z)
        V = list(X[:, :, p].astype(int))
        for a, b, t in zip(A, B, T):
            V.append(t >> (V[a] + 2 * V[b]) & 1)
        for i, k in enumerate(range(c.at[-2], c.at[-1])):
            votes[i // c.votes] += 2 * V[k] - 1
        if m.zone[p] not in use:
            on = np.zeros(c.at[-1], bool)
            on[c.at[-2]:] = True
            for k in range(c.at[-1] - 1, c.d - 1, -1):
                if on[k]:
                    t = [int(T[k - c.d]) >> i & 1 for i in range(4)]
                    on[A[k - c.d]] |= t[0] != t[1] or t[2] != t[3]
                    on[B[k - c.d]] |= t[0] != t[2] or t[1] != t[3]
            use[m.zone[p]] = on[c.d:]
    z = votes * float(scale)
    loss = (np.log(np.exp(z - z.max(0)).sum(0)) + z.max(0) - z[y, np.arange(len(y))]).sum()
    nats = sum(m.word[g] * (len({tuple(w[r, g] for w in m.Z) for r in use if use[r][g]} or {0}) - 1) for g in range(c.K))
    return loss, nats + (P * np.log(len(use)) if nats else 0)


class Watched(ks.Zones):
    """Tells which kind of move is being evaluated. A state that is set twice without a look was put back in between"""
    base = pending = None

    def state(self):
        return self.zone.copy(), self.R, np.stack([w.copy() for w in self.Z])

    def sync(self):
        super().sync()
        if self.pending is not None:
            self.base = self.pending
        self.pending = self.state()

    def rerun(self, live):
        now = self.state()
        if self.base is not None:
            changed = (now[2][:, np.unique(now[0])] != self.base[2][:, np.unique(now[0])]).any((0, 1)).sum()
            self.kind = 'division' if now[1] != self.base[1] else 'position' if (now[0] != self.base[0]).any() else 'several gates' if changed > 1 else 'one gate' if changed else 'none'
            if self.kind == 'one gate' and len({z.tobytes() for z in now[2][:, np.unique(now[0])].transpose(1, 0, 2)}) > 1:
                self.kind = 'one gate, zones differ'
        self.base, self.pending = now, None
        return super().rerun(live)


def check():
    W, y, Wt, yt = bits('mirrored', 1200, 7)
    X = aba_bits(1200, 7, slice(20, 40))
    assert all((a == b).all() for a, b in zip((W, y, Wt, yt), X))  # the own way to the bits is that of the main learner
    assert picture(truth('mirrored')) == 'A' * 13 + '.' * 7 + 'B' * 13 and picture(truth('aba')) == 'AAAAAA.......B.......AAAAAA'.replace('B', 'B' * 7)
    real, seen, worst = ks.softmax, {}, [0., 0.]
    for splits in (None, (.05, .3)):  # divided by evidence, and at fixed times
        m, waiting = Watched(len(W), 10, 40, 4, rng := np.random.default_rng(1), 3), []

        def compare(Z, y, scale, prob):
            loss = real(Z, y, scale, prob)
            waiting.append((m.kind, loss, *plain(m, W, y, scale)))
            return loss
        old = m.description

        def nats(live):
            n = old(live)
            if waiting:
                kind, loss, loss2, n2 = waiting.pop()
                assert abs(loss - loss2) < 1e-5 * loss2 and abs(n - n2) < 1e-6 * (1 + n2), (kind, loss, loss2, n, n2)
                worst[:] = max(worst[0], abs(loss - loss2) / loss2), max(worst[1], abs(n - n2))
                seen[kind] = seen.get(kind, 0) + 1
            return n
        m.description, ks.softmax = nats, compare
        try:
            ks.learn_zones(m, W, y, rng, 100, 4, price=.1, splits=splits, sharp0=1.4, sharp=1.4)
        finally:
            ks.softmax = real
        assert m.R > 1, 'never divided'
    print('evaluations by kind of move:', ', '.join(f'{k} {n}' for k, n in sorted(seen.items())))
    assert {'division', 'position', 'several gates', 'one gate', 'one gate, zones differ'} <= set(seen)
    print(f'loss and description after each of them equal a direct evaluation (largest difference {worst[0]:.0e} of the loss, {worst[1]:.0e} nats); bits are those of the main learner')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--curves', default='mirrored', choices=list(BORDERS))
    p.add_argument('--method', default='zones', choices=['zones', 'whole', 'learned', 'place'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--gates', type=int, default=2048)
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--pick', type=int, default=8)
    p.add_argument('--price', type=float, default=.3)
    p.add_argument('--zones', type=int, default=5, help='at most so many')
    p.add_argument('--sure', type=float, default=3., help='standard errors of evidence for a new zone')
    p.add_argument('--worth', type=float, default=1., help='nats per gate that a new zone must gain')
    p.add_argument('--tries', type=int, default=2, help='positions that try another zone, per step')
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    check() if a.mode == 'check' else run(a)
