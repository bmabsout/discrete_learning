"""
Upper bound for a translation of the inputs per zone: it is set by hand, on the real curves, before anything learns.
Every position reads its bits through relays: relay i passes bit source[p, i] of the same position, negated or not.

  two      two zones; a window that crosses the border belongs to the side on which most of it lies (4 and 4: the first)
  windows  every crossing window has its own translation: units that lie wholly in the mirrored part are translated, units
           across the border cannot be, because x_b - x_a turned upside down is a difference only if both numbers are turned

  python relays_told.py learn --curves mirrored --way two --zones 1 --seed 1
"""
import argparse
import time

import numpy as np

import known_structure as ks
import zones_on_curves as zc

P = ks.P


def by_hand(kind, way):
    """(source, invert) for every position and bit"""
    turned = np.zeros(zc.PLACES, bool)
    turned[{'mirrored': slice(20, 40), 'aba': slice(13, 27), 'ordinary': slice(0)}[kind]] = True
    up, no = ks.rule('upside')
    source, invert = np.tile(np.arange(len(up)), (P, 1)), np.zeros((P, len(up)), np.uint8)
    width = np.concatenate([np.full(ks.BINS * (ks.WINDOW - w + 1), w) for _, w in ks.FILTERS])
    offset = np.concatenate([np.tile(np.arange(ks.WINDOW - w + 1), ks.BINS) for _, w in ks.FILTERS])
    for p in range(P):
        if way == 'two':
            on = np.full(len(up), turned[p:p + ks.WINDOW].sum() > ks.WINDOW / 2)
        else:
            on = np.array([turned[p + o:p + o + w].all() for o, w in zip(offset, width)])
        source[p, on], invert[p, on] = up[on], no[on]
    return source, invert


def translate(W, source, invert):
    return np.ascontiguousarray(np.stack([W[s, :, p] ^ v[:, None] for p, (s, v) in enumerate(zip(source, invert))], 2))


def run(a):
    W, y, Wt, yt = zc.bits(a.curves, a.examples, 7)
    W, Wt = (translate(w, *by_hand(a.curves, a.way)) for w in (W, Wt))
    rng, start, log = np.random.default_rng(a.seed), time.perf_counter(), []
    m = ks.Zones(len(W), 10, a.gates // 4, 4, rng, a.zones)
    live = ks.learn_zones(m, W, y, rng, a.steps, 8, price=a.price, inputs=.5, sharp0=1.4, sharp=1.4, log=log)
    train, test = (100 * float((m.run(x).argmax(0) != z).mean()) for x, z in ((W, y), (Wt, yt)))
    v = ks.versions(m, live)
    count = np.array([len(np.unique(x[x >= 0])) for x in v.T])
    print(f'{a.curves}, by hand ({a.way}), at most {a.zones} zones of gates, price {a.price:g} | seed {a.seed} | wrong: train {train:.1f}% test {test:.1f}% | description {m.description(live):.0f} nats'
          f' | gates {(count > 0).sum()}, split {(count > 1).sum()}, different gates {count.sum()} | zones {ks.by_first(m.zone)} | {time.perf_counter() - start:.0f} s', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['learn'])
    p.add_argument('--curves', default='mirrored')
    p.add_argument('--way', default='two', choices=['two', 'windows'])
    p.add_argument('--zones', type=int, default=1)
    p.add_argument('--price', type=float, default=.1)
    p.add_argument('--gates', type=int, default=2048)
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--seed', type=int, default=1)
    run(p.parse_args())
