"""
Keep, free in part, or drop a proposed sharing: a trial on new curves instead of a verdict.

  1  shared    a circuit learns with full sharing along the proposed map (right or wrong order of the places, or the mirror)
  2  judge     z of judge_sharing.py (`alone`) on new curves. z > 3 only opens a trial, it drops nothing
  3  trial     from that circuit on, two copies learn on all curves so far, for the same time:
                 kept    goes on sharing fully
                 freed   places may depart one by one; in one slot, places with the same gate may still change it together
               and new curves decide: nats per curve, difference with its standard error over the curves. The best that beats kept by more than 3 s.e. wins, otherwise kept stays (trial.py)
  4  left      how many places of the winner still have a partner under the map, compared with circuits that never shared
Votes are turned into probabilities by one sharpness, a mixture over a fine grid of scales, the same for both.

  python free_by_trial.py --map right|wrong|mirror --data 7 [--price 0] [--none: also a circuit that never shared, for the same time in all]
"""
import argparse

import numpy as np

from from_scratch import KIND, P, SCALES, Circuit, learn, prepare
from judge_sharing import judge, z
from shared_scaling import softmax
from trial import trial, ahead

def left(m, map_):
    """Share of the places at work whose gate at least one place that the map ties to it has too, relative to the place,
    their number, and of those that share the part whose gate reads its own place only (such a gate does not depend on any order)"""
    use = m.live[m.d:].reshape(m.K, P) & (KIND[m.T] > 0)
    same = n = own = 0
    for k in range(m.K):
        ps = np.flatnonzero(use[k])
        q = KIND[m.T[k]][:, None] >> [0, 1] & 1
        for p in ps:
            to = ps[ps != p] if map_ != 'mirror' else ps[ps == P - 1 - p]
            turn = 1 if map_ != 'mirror' else -1
            hit = ((m.T[k, to] == m.T[k, p]) & (m.C[k, to] * q[to] == m.C[k, p] * q[p]).all(1) & (m.O[k, to] * q[to] == turn * m.O[k, p] * q[p]).all(1)).any()
            same += hit
            own += hit and not (m.O[k, p] * q[p]).any()
            n += 1
    return 100 * same / max(n, 1), n, 100 * own / max(same, 1)


def circuit(way, price, seed, base=False):
    return Circuit(8, [128] * 2, 12, 10, np.random.default_rng(seed), way, float(price), 39, False, way == 'copies', base)


def copy(m, to):
    to.C[:], to.O[:], to.T[:], to.s = m.C, m.O, m.T, m.s
    return to


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--map', choices=['right', 'wrong', 'mirror'], default='right')
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--known', type=int, default=2000)
    p.add_argument('--new', type=int, default=4000, help='curves that decide the trial')
    p.add_argument('--rate', type=float, default=.225, help='seconds to learn for every curve')
    p.add_argument('--price', type=float, nargs='*', default=[0.], help='of a departing place, as in --base of from_scratch.py; right and wrong only')
    p.add_argument('--none', action='store_true')
    p.add_argument('--started', action='store_true', help='also a circuit that starts from the shared one but forgets the map: is it the sharing or the start?')
    p.add_argument('--save', help='folder for the circuits')
    a = p.parse_args()
    n, N = a.known, 2 * a.known
    X, y, Xt, yt = prepare(N + a.new, a.data, 8, a.map == 'wrong')
    order = np.random.default_rng([a.data, a.seed, 1]).permutation(len(y))
    X, y = np.ascontiguousarray(X[:, order]), y[order]
    first, both, new = [np.ascontiguousarray(X[:, i:j]) for i, j in ((0, n), (0, N), (N, None))]
    way = 'mirror' if a.map == 'mirror' else 'given'
    m = circuit(way, 0, [a.seed, 1])
    learn(m, first, y[:n], seconds=a.rate * n, sharp=1., awake=True)
    S = m.run(Xt)[1].astype(np.int64)
    fitted = int(np.argmin([softmax(S, yt, np.float32(x), np.zeros(S.shape, np.float32)) for x in SCALES]))
    out, *_ = judge(m, (first, y[:n]), (np.ascontiguousarray(X[:, n:N]), y[n:N]), 999 * (P // 2 if way == 'mirror' else 1), 128, np.random.default_rng([a.seed, 9]), fitted)
    _, score = z(out['alone'])
    wrong = lambda m: 100 * (m.run(Xt)[1].argmax(0) != yt).mean()
    print(f'{a.map} data {a.data} seed {a.seed} | shared from {n}: test {wrong(m):.1f}% | z {score:.2f} trial {"opened" if score > 3 else "not opened"}', end='')
    made = {}

    def arm(name, c, start):
        def go(seconds):
            if start:
                copy(m, c)
            learn(c, both, y[:N], seconds=seconds, sharp=1., awake=not start)
            made[name] = c
            return lambda X: c.run(X)[1]
        return name, go, 0 if start else a.rate * n                  # who never shared has not had the time of the first part

    def say(name, costs):
        c = made[name]
        share, gates, own = left(c, a.map)
        text = f' | {name}: {costs[name].mean():.4f} nats per curve, test {wrong(c):.1f}%, still shared {share:.1f}% of {gates} ({own:.0f}% of them read their own place only)'
        for k in list(costs)[:-1]:
            text += f', against {k} %+.0f nats z %+.2f' % ahead(costs[name], costs[k])
        print(text, end='', flush=True)
        if a.save:
            np.savez(f'{a.save}/t_{a.map}_{a.data}_{name.replace(" ", "_")}.npz', C=c.C, O=c.O, T=c.T, s=c.s, cost=costs[name])

    arms = [arm('kept', circuit(way, 0, [a.seed, 2]), True)]
    arms += [arm(f'freed price {x:g}', circuit('free', 0, [a.seed, 3]) if way == 'mirror' else circuit('copies', x, [a.seed, 3], True), True) for x in a.price]
    if a.started:
        arms.append(arm('started', circuit('free', 0, [a.seed, 5]), True))
    if a.none:
        arms.append(arm('never shared', circuit('free', 0, [a.seed, 4]), False))
    who, _ = trial(arms, (new, y[N:]), a.rate * N, say=say)
    print(f' | new curves choose: {who}; rule: {who if score > 3 else "kept (no trial)"}')
