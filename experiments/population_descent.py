"""
PopDescent (Pomalapally, Mabsout, Mancuso, arXiv 2310.14671) for circuits: where does the
gradient end and random search begin?

PopDescent alternates local updates of a population with a global step: the m fittest stay,
the others are replaced by mutated copies of fitter ones, mutated more the lower the fitness.
Here

  individual   a circuit, with its own heat and sharpness of the votes as hyperparameters
  local update some sweeps of the exact gradient over bits and structure (reuse_descent.py)
  fitness      the share of the data that the circuit explains away: 1 - (loss + description)
               / (nats of the raw outputs). It is between 0 and 1 and needs no held-out data
  mutation     new random patterns in a share of the slots, and log-normal steps of the
               hyperparameters, both in proportion to 1 - fitness

There is no schedule: the heat only changes by selection. Methods, all with the same time on the clock:

  tuned        independent runs, heat and sharpness set by hand for the task, heat cools down
  random       independent runs, hyperparameters drawn at random, heat cools down
  pop          PopDescent from the same random hyperparameters
  pop-fixed    PopDescent without any mutation: selection only
  pop-blind    PopDescent whose local update proposes at random and keeps improvements
  pop-fpl      PopDescent whose fitness is a formula of Fulfillment Priority Logic (El Mabsout,
               Abdelgawad, Mancuso, arXiv 2503.05818): every output must be explained, so the
               worst one counts most, and a short description comes second

  grow         PopDescent on short numbers first. The circuits then get more cells, as copies of
               the ones in the middle, and learn on longer numbers (--sizes)

The budget is time on the clock, equal for all methods, or --steps: a number of sweeps over all gates.
Only the second gives the same circuits when it is repeated.

In every method the circuit with the lowest loss + description is the one that is kept.
pop-fpl needs https://github.com/fulfilium/fulfillment-priority-logic. The predictions made before
the runs, and their outcomes, are in the Dialectic store `claims` beside this file.

  python population_descent.py compare [--names 'a - b' ...] [--methods pop random] [--batches 8]
"""
import argparse
import time

import numpy as np
from numba import njit, prange

import reuse_descent as rd

try:
    import fulfillment_priority_logic as fpl
except ImportError:
    fpl = None

TUNED = {'a + b': (200, 1., 1.), 'a - b': (200, 1., 1.), '5 * a': (200, 1., 1.), 'a > b': (1000, 5., 1.), 'max(a, b)': (1000, 5., .5),
         'a + b + c': (500, 15., .5), 'a * b': (200, 5., .3), 'root(a)': (400, 5., .3)}  # examples, heat, sharpness
SHARPS = np.array([.1, .15, .2, .3, .5, .7, 1., 1.5, 2., 3.])


@njit(parallel=True, cache=True)
def step(seeds, address, vote, X, Y, U, votes, sweeps, heat, sharp, cool, blind, A, B, T, history):
    for i in prange(len(seeds)):
        rd.descend(seeds[i], address, vote, X, Y, U, votes, sweeps, 1., heat[i], sharp[i], 9, A[i], B[i], T[i], history[i], cool, blind)


def nats(c, address, vote, X, Y, U, votes):
    """Nats to describe the circuit, and each output with its help, at the best sharpness of the votes"""
    M, K = c[0].shape
    d = 1 + M * U
    live = np.zeros(d + M * K, bool)
    rd.mark(address, d, *c, vote, live)
    margin = (2 * Y.astype(int) - 1) * rd.predict(c, address, vote, X, len(Y))
    losses = min((np.log1p(np.exp(-margin * s / votes ** .5)).sum(1) for s in SHARPS), key=np.sum)
    return rd.description(d, *c, live, np.log(address.shape[1]), np.log(16.)), losses


def fulfillment(description, losses, raw):
    """FPL: the share of each output that is explained, all of them wanted, then a short description"""
    share = lambda left, all_: np.clip(1 - left / all_, 0, 1)
    parts = [fpl.Var(f'output{o}') for o in range(len(losses))]
    spec = fpl.And(fpl.And(*parts, p=-1), fpl.Offset(fpl.Var('short'), .5), p=-1)
    values = {f'output{o}': share(l, raw / len(losses)) for o, l in enumerate(losses)}
    return float(fpl.evaluate(spec, {**values, 'short': share(description, raw)}).value)


def search(method, rng, seconds, steps, rounds, elite, address, vote, X, Y, U, votes, A, B, T, heat, sharp, raw, measure, score, fresh):
    """Local updates and, for a population, selection and mutation, until the time is up. Changes A, B, T, heat, sharp"""
    pop, blind = method.startswith('pop') or method == 'grow', method == 'pop-blind'
    start, part, r, done = time.perf_counter(), steps // rounds if steps else 2, 0, 0
    while True:  # a fixed number of steps, or pieces of about seconds / rounds each, the first ones are shorter to find the speed
        begin = time.perf_counter()
        f = done / steps if steps else (begin - start) / seconds
        now = heat if pop else heat * max(0., 1 - f / .8)
        step(rng.integers(1 << 30, size=len(A)), address, vote, X, Y, U, votes, part, now, sharp, False, blind, A, B, T, np.zeros((len(A), part, 2)))
        end = time.perf_counter()
        done += part
        if steps:
            if done + part > steps:
                break
            select = True
        else:
            left = seconds - (end - start)
            if left <= 0:
                break
            part = max(1, min(4 * part, int(part * min(seconds / rounds, left) / (end - begin))))
            r += end - start > (r + 1) * seconds / rounds
            select = end - start > r * seconds / rounds and end - begin > .5 * min(seconds / rounds, left)
        if pop and select:
            fitness = np.array([fulfillment(*m, raw) for m in measure()]) if method == 'pop-fpl' else np.clip(1 - score() / raw, 0, 1)
            order = np.argsort(fitness)
            weights = (fitness + 1e-6) / (fitness + 1e-6).sum()
            size, K = len(A), A.shape[2]
            chosen = rng.choice(size, size - elite, p=weights)
            new = [(A[c].copy(), B[c].copy(), T[c].copy(), heat[c], sharp[c], 1 - fitness[c]) for c in chosen]
            for i, (a, b, t, h, z, strength) in zip(order, new):
                if method != 'pop-fixed':
                    for k in np.flatnonzero(rng.random(K) < .2 * strength):
                        w = fresh()
                        a[:, k], b[:, k], t[:, k] = w[0][k], w[1][k], w[2][k]
                    h, z = h * 2 ** rng.normal(0, 2 * strength), np.clip(z * 2 ** rng.normal(0, strength), .05, 3)
                A[i], B[i], T[i], heat[i], sharp[i] = a, b, t, h, z


def stretch(name, n, new):
    """For every cell of the layout for size `new`, the cell of the layout for size `n` that it copies"""
    middle = lambda i, old, more: np.where(i < old // 2, i, np.maximum(old // 2, i - more))
    if name == rd.GRID:
        i, j = np.divmod(np.arange(new * (new + 1)), new + 1)
        return middle(i, n, new - n) * (n + 1) + middle(j, n + 1, new - n)
    if name == rd.ROOT:
        q, s = np.divmod(np.arange(2 * new * (new + 2)), new + 2)
        return (2 * middle(q // 2, n, new - n) + q % 2) * (n + 2) + middle(s, n + 2, new - n)
    cells = lambda n: len(rd.wiring(name, n, 24, 5)[0])
    return middle(np.arange(cells(new)), cells(n), new - n)


def run(name, method, seed, seconds, sizes=None, steps=None, size=8, elite=5, rounds=20, K=24, votes=5, save=None):
    examples, heat0, sharp0 = TUNED[name]
    two = name in (rd.GRID, rd.ROOT)
    sizes = sizes or ([4] if two else [12])
    n, longer = sizes[-1], 12 if two else 64
    stages = sizes if method == 'grow' else [n]
    rng = np.random.default_rng(seed)
    U = rd.INPUTS[name]
    population = None
    for stage in stages:
        X, Y = rd.data(name, stage, examples, rng)
        address, vote = rd.wiring(name, stage, K, votes)
        M, codes = address.shape
        fresh = lambda: [rng.integers(0, codes - K + np.arange(K)), rng.integers(0, codes - K + np.arange(K)), rng.integers(1, 15, K)]
        if population is None:
            A, B, T = (np.repeat(np.stack(w)[:, None], M, 1) for w in zip(*[fresh() for _ in range(size)]))
            heat, sharp = np.exp(rng.uniform(np.log(.3), np.log(30), size)), np.exp(rng.uniform(np.log(.15), np.log(1.5), size))
            if method == 'tuned':
                heat[:], sharp[:] = heat0, sharp0
        else:
            A, B, T = (w[:, stretch(name, last, stage)].copy() for w in population)
        last = stage
        raw = Y.size * np.log(2)
        measure = lambda: [nats((A[i], B[i], T[i]), address, vote, X, Y, U, votes) for i in range(size)]
        score = lambda: np.array([d + losses.sum() for d, losses in measure()])
        search(method, rng, seconds / len(stages), steps and steps // len(stages), rounds, elite, address, vote, X, Y, U, votes, A, B, T, heat, sharp, raw, measure, score, fresh)
        population = A, B, T
    totals = score()
    i = totals.argmin()
    c = A[i], B[i], T[i]
    Xt, Yt = rd.data(name, n, 2000, rng)
    seen = {x.tobytes() for x in X.T}  # with few possible inputs many of these were used for learning
    unused = np.array([x.tobytes() not in seen for x in Xt.T])
    unseen = rd.wrong_numbers(rd.predict(c, address, vote, Xt[:, unused], len(Y)), Yt[:, unused])
    far = rd.extend(c, name, n, longer, K, votes, np.random.default_rng(5))
    perfect = sum(rd.wrong_numbers(rd.predict((A[j], B[j], T[j]), address, vote, Xt, len(Y)), Yt) == 0 for j in range(size))
    if save:
        np.savez(save, A=c[0], B=c[1], T=c[2])
    return unseen, far, totals[i], perfect, heat[i], sharp[i]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['compare'])
    p.add_argument('--names', nargs='*', default=['a - b', 'max(a, b)', 'a + b + c', 'a * b'])
    p.add_argument('--methods', nargs='*', default=['tuned', 'random', 'pop', 'pop-fixed', 'pop-blind', 'pop-fpl'])
    p.add_argument('--batches', type=int, default=8)
    p.add_argument('--seconds', type=float, default=10., help='per batch of 8 circuits')
    p.add_argument('--steps', type=int, help='sweeps per batch instead of seconds')
    p.add_argument('--seed', type=int, default=100)
    p.add_argument('--sizes', type=int, nargs='*', help='lengths of the numbers, the last one counts')
    p.add_argument('--save', help='folder for the kept circuits')
    a = p.parse_args()
    for name in a.names:
        run(name, 'pop', 0, .5, a.sizes), run(name, 'pop-blind', 0, .5, a.sizes)  # compile
        rows = {m: [] for m in a.methods}
        for b in range(a.batches):  # one after the other, so that a slow machine hits all methods alike
            for m in a.methods:
                rows[m].append(run(name, m, a.seed + b, a.seconds, a.sizes, a.steps, save=a.save and f'{a.save}/{m}_{a.seed + b}.npz'))
        for m, r in rows.items():
            r = np.array(r)
            better = [(r[:, 2] < np.array(rows[o])[:, 2]).sum() for o in a.methods]
            print(f'{name} | {m:9} | lower total than', ', '.join(f'{o} {b}' for o, b in zip(a.methods, better) if o != m), f'of {a.batches}')
            print(f'{name} | {m:9} | kept circuit perfect (unseen and longer numbers) in {((r[:, 0] == 0) & (r[:, 1] == 0)).sum()}/{a.batches}, unseen wrong: middle {np.median(r[:, 0]):.1f}%, mean {r[:, 0].mean():.1f}%'
                  f' | total {np.median(r[:, 2]):.0f} nats | perfect circuits {int(r[:, 3].sum())}/{8 * a.batches} | heat {np.median(r[:, 4]):.1f} sharp {np.median(r[:, 5]):.2f} | {a.steps or a.seconds:g} {"steps" if a.steps else "s"}', flush=True)
