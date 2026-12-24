"""
Can a population choose the price of a split while the circuit learns?

In discover_sharing.py all positions start with one circuit and gates split off where that pays. The
price of a split, the sharpness of the votes and the number of gates per step are set by hand.
Here Population Descent (arXiv 2310.14671, see population_descent.py) chooses them:

  individual   a Shared circuit with its own price, sharpness and pick
  local update some steps of discover_sharing.learn, the same number of gate-steps for everyone
  fitness      1 - cross entropy / (nats by chance) on examples held out from the training set,
               at the best sharpness of the votes for each circuit, clipped to 0 .. 1
  selection    the `elite` fittest stay, the others are replaced by copies of circuits drawn in
               proportion to their fitness
  mutation     log-normal steps of price, sharpness and pick of these copies, in proportion to
               1 - fitness, and with --genes new random patterns in some of the gates

Methods, all with the same total of gate-steps (number of gates that are scored, over all circuits):

  pop          PopDescent from random settings
  random       the same random settings, no selection before the end: the held-out set picks the best
  single       one circuit at a price set by hand, all training examples, all gate-steps

--anneal: the votes get sharper on the usual schedule, and an individual's sharpness is where it ends.
Without it there is no schedule: the sharpness changes only by selection and mutation.
--refit R: the last share R of all gate-steps goes to the best circuit alone, now with the held-out
examples as well. Test data is only used for printing, never for a choice.

  python population_sharing.py check
  python population_sharing.py learn --method pop --anneal --half-mirrored
"""
import argparse
import copy
import time

import numpy as np

from discover_sharing import Shared, learn, prepare, shared_part
from shared_scaling import softmax

SHARPS = np.array([.1, .15, .2, .3, .5, .7, 1., 1.5, 2., 3.])
RANGES = np.array([[.01, 10.], [.1, 3.], [1., 32.]])  # of price, sharpness, pick. The first settings are drawn from START
START = np.array([[.01, 10.], [.3, 3.], [2., 16.]])


def fitness(m, X, y):
    """Share of the nats of the classes that the circuit explains, and percent of wrong classes"""
    Z, prob = m.run(X), np.zeros((m.c.J, len(y)), np.float32)
    loss = min(softmax(Z, y, np.float32(s / (m.c.votes * m.P) ** .5), prob) for s in SHARPS)
    return float(np.clip(1 - loss / (len(y) * np.log(m.c.J)), 0, 1)), 100 * float((Z.argmax(0) != y).mean())


def draw(rng, size):
    """Random settings: rows of price, sharpness, pick"""
    return np.exp(rng.uniform(*np.log(START).T, (size, 3)))


def child(m, h, strength, rng, spread, genes):
    """A mutated copy of circuit m with settings h"""
    m.V, m.S = None, None  # large, and computed again anyway
    m, P = copy.deepcopy(m), m.P
    g = np.flatnonzero(rng.random(m.c.K) < genes * strength)
    if len(g):
        m.A[P, g], m.B[P, g], m.T[P, g] = rng.integers(0, m.c.below[g]), rng.integers(0, m.c.below[g]), rng.integers(1, 15, len(g))
        for w in (m.A, m.B, m.T):
            w[:P, g] = np.where(m.who[:, g] == 0, w[P, g], w[:P, g])
    step = rng.normal(0, 1, 3) * np.array([2., 1., 1.]) * spread * strength  # in doublings
    return m, np.clip(h * 2 ** step, *RANGES.T)


def go(m, h, X, y, rng, budget, start, stop, anneal):
    """Local update: from gate-step `start` to `stop` on a schedule of `budget` gate-steps"""
    price, sharp, pick = h
    pick = max(1, int(round(pick)))
    first, last = round(start / pick), round(stop / pick)
    m.steps = getattr(m, 'steps', 0) + pick * (last - first)
    whole = budget / pick
    return learn(m, X, y, rng, last - first, pick, price=price, sharp0=.03 if anneal else sharp, sharp=sharp, together=True, span=(first / whole, last / whole), resume=start > 0)


def fresh(d, a, P, rng):
    m = Shared(d, 10, a.gates // a.depth, a.depth, P, rng)
    m.free = True
    return m


def search(a, W, y, P, rng, report=lambda *_: None):
    """Learns by one of the methods. Returns the circuit, which gates are at work, its settings, and the history of the population"""
    if a.method == 'single':
        m, h = fresh(len(W), a, P, rng), np.array([a.price, a.sharp, a.pick])
        return m, go(m, h, W, y, rng, a.budget, 0, a.budget, not a.steady), h, []
    order = np.random.default_rng(1000 + rng.integers(1 << 30)).permutation(len(y))
    out, kept = order[:a.holdout], order[a.holdout:]
    X, yx, H, yh = W[:, kept], y[kept], W[:, out], y[out]
    each, history = a.budget / a.size, []  # gate-steps per circuit if there is no refit
    ms, hs = [fresh(len(W), a, P, rng) for _ in range(a.size)], draw(rng, a.size)
    if a.fixed_pick:
        hs[:, 2] = a.fixed_pick
    ends = np.linspace(0, (1 - a.refit) * each, a.rounds + 1)
    for r in range(a.rounds):
        for i in range(a.size):
            go(ms[i], hs[i], X, yx, rng, each, ends[r], ends[r + 1], a.anneal)
        fit, bad = np.array([fitness(m, H, yh) for m in ms]).T
        best = int(fit.argmax())
        history.append((fit.copy(), hs.copy(), bad))
        report(r, ms, hs, fit, bad)
        if a.method == 'pop' and r < a.rounds - 1:
            order = np.argsort(fit)
            weights = (fit + 1e-6) / (fit + 1e-6).sum()
            chosen = rng.choice(a.size, a.size - a.elite, p=weights)
            new = [child(ms[c], hs[c], 1 - fit[c], rng, a.spread, a.genes) for c in chosen]
            for i, (m, h) in zip(order, new):
                ms[i], hs[i] = m, h
                if a.fixed_pick:
                    hs[i, 2] = a.fixed_pick
    m, h = ms[best], hs[best]
    live = go(m, h, W, y, rng, a.budget, (1 - a.refit) * a.budget, a.budget, a.anneal)
    return m, live, h, history


def check():
    rng = np.random.default_rng(0)
    W, y, P = rng.integers(0, 2, (10, 80, 5)).astype(np.uint8), rng.integers(0, 10, 80), 5
    a = argparse.Namespace(gates=80, depth=4, budget=2000, size=4, elite=2, rounds=5, holdout=20, refit=.25, anneal=True, spread=1., genes=.2, fixed_pick=0, steady=False, price=.3, sharp=1., pick=3)
    for method in ('single', 'random', 'pop'):
        a.method = method
        m, live, h, history = search(a, W, y, P, rng)
        f = m.who == 0
        assert all((w[:P][f] == np.broadcast_to(w[P], f.shape)[f]).all() for w in (m.A, m.B, m.T))
        if method == 'random':
            assert all((x[1] == history[0][1]).all() for x in history)
        if method == 'pop':  # settings really move, and stay in range
            assert (history[0][1] != history[-1][1]).any() and all((x[1] >= RANGES[:, 0]).all() and (x[1] <= RANGES[:, 1]).all() for x in history)
    # a copy does not share memory with its parent, and one without mutation is the same circuit
    c, h = child(m, h, 0., rng, 1., .2)
    before = m.run(W).copy()
    assert (c.run(W) == before).all()
    go(c, h, W, y, rng, 100, 1, 100, True)
    assert (m.run(W) == before).all()
    # one run of go is the usual learn
    x, z = (fresh(10, a, P, np.random.default_rng(5)) for _ in range(2))
    go(x, (.3, 1., 3), W, y, np.random.default_rng(6), 300, 0, 300, True)
    learn(z, W, y, np.random.default_rng(6), 100, 3, price=.3, together=True)
    assert (x.A == z.A).all() and (x.who == z.who).all() and (x.T == z.T).all()
    print('followers equal the pattern, settings move only in the population, copies are independent, single is the usual learn')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--method', choices=['pop', 'random', 'single'], default='pop')
    p.add_argument('--data', type=int, default=7, help='7 is for tuning')
    p.add_argument('--examples', type=int, default=4000)
    p.add_argument('--gates', type=int, default=512, help='per position')
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--budget', type=int, default=48000, help='gate-steps of all circuits together')
    p.add_argument('--size', type=int, default=4, help='circuits in the population')
    p.add_argument('--elite', type=int, default=2)
    p.add_argument('--rounds', type=int, default=10)
    p.add_argument('--holdout', type=int, default=600)
    p.add_argument('--refit', type=float, default=0.)
    p.add_argument('--anneal', action='store_true')
    p.add_argument('--spread', type=float, default=1., help='of the mutation of the settings')
    p.add_argument('--genes', type=float, default=0., help='share of gates replaced at fitness 0')
    p.add_argument('--fixed-pick', type=int, default=0, help='0: the population chooses the pick too')
    p.add_argument('--price', type=float, default=.3, help='for --method single, like the next two')
    p.add_argument('--sharp', type=float, default=1.)
    p.add_argument('--pick', type=int, default=4)
    p.add_argument('--steady', action='store_true', help='single: the votes keep the same sharpness all the time')
    p.add_argument('--half-mirrored', action='store_true')
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    if a.mode == 'check':
        check()
    else:
        a.window, a.stride, a.shuffled, a.half_shuffled, a.flip, a.encoding = 16, 2, False, False, 0., None
        W, y, Wt, yt = prepare(a)
        P = W.shape[2]
        start = time.process_time()
        m, live, h, history = search(a, W, y, P, np.random.default_rng(a.seed))
        took = time.process_time() - start
        (_, train), (fit, test) = fitness(m, W, y), fitness(m, Wt, yt)
        show = lambda i: ' '.join(f'{x[1][x[0].argmax(), i]:.2g}' for x in history)
        middle = ' '.join(f'{np.exp(np.log(x[1][:, 0]).mean()):.2g}' for x in history)
        print(f'{"half mirrored" if a.half_mirrored else "in order"} | {a.method} | seed {a.seed} | wrong: test {test:.1f}% train {train:.1f}% | fitness on test data {fit:.3f}'
              f' | price {h[0]:.2g} sharp {h[1]:.2g} pick {h[2]:.2g} | shared {shared_part(m, live):.0f}%'
              + (f' | held out: {" ".join(f"{x[2][x[0].argmax()]:.0f}" for x in history)} % wrong, fitness {" ".join(f"{x[0].max():.2f}" for x in history)} | over time, best: price {show(0)}, sharp {show(1)}, pick {show(2)}; mean price {middle}'
                 f'; last prices {" ".join(f"{v:.2g}" for v in history[-1][1][:, 0])} with fitness {" ".join(f"{v:.2f}" for v in history[-1][0])}' if history else '') + f' | {took:.0f} s', flush=True)
