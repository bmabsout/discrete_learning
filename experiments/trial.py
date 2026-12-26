"""
A trial: copies learn for equal time, and new examples decide. It knows nothing of what is being tried.

  arms      list of (name, go, owed). go(seconds) learns and returns a function X -> votes (classes x examples).
            The first arm is the one in office. `owed` is time the others have already had and this one has not.
  decision  nats per example on examples no arm has learned from. An arm must beat the first by more than MARGIN standard
            errors of the paired difference and by more than LEAST nats in all; of those that do, the one with the fewest nats
            wins. If none does, the first stays. Arms named in `shown` are only reported and cannot win.
            The standard error over examples does not contain the luck of learning. LEAST stands for it: equal learners with other
            random numbers were 19, 46, 50 and 128 nats apart on 4000 examples (MNIST-1D, tuning data 7, 50, 98).

  python trial.py --check
"""
import sys

import numpy as np

FINE = .02 * 2 ** (np.arange(241) / 24)
MARGIN = 3.
LEAST = 150.


def nats(S, y):
    """Nats per example in turn. One sharpness turns votes into probabilities: a mixture over FINE, weighted by the examples before"""
    S = S.astype(float) - S.max(0)
    own = S[y, np.arange(len(y))]
    L = np.array([s * own - np.log(np.exp(s * S).sum(0)) for s in FINE])
    total = np.concatenate([np.zeros((len(FINE), 1)), np.cumsum(L, 1)], 1)
    top = total.max(0)
    mix = top + np.log(np.exp(total - top).mean(0))
    return mix[:-1] - mix[1:]


def ahead(a, b):
    """By how many nats in all a costs less than b, and that in standard errors over the examples"""
    d = b - a
    return d.sum(), d.mean() / max(d.std(ddof=1), 1e-12) * len(d) ** .5


def decide(costs, margin=MARGIN, least=LEAST, shown=()):
    names = [k for k in costs if k not in shown]
    able = []
    for k in names[1:]:
        gain, errors = ahead(costs[k], costs[names[0]])
        if gain > least and errors > margin:
            able.append(k)
    return min(able, key=lambda k: costs[k].sum()) if able else names[0]


def trial(arms, new, seconds, margin=MARGIN, say=None, least=LEAST, shown=()):
    """Winner's name and every arm's nats per new example"""
    X, y = new
    costs = {}
    for name, go, owed in arms:
        costs[name] = nats(go(seconds + owed)(X), y)
        if say:
            say(name, costs)
    return decide(costs, margin, least, shown), costs


if __name__ == '__main__' and '--check' in sys.argv:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 10, 500)
    good = rng.integers(0, 12, (10, 500))
    good[y, np.arange(500)] += 6
    # all orders of the examples cost the same in total: the nats in turn add up to one mixture over whole runs
    turn = rng.permutation(500)
    assert abs(nats(good, y).sum() - nats(good[:, turn], y[turn]).sum()) < 1e-6
    # the costs are those of real probabilities: over the ten labels of the next example they add up to 1
    last = [np.exp(-nats(good, np.r_[y[:-1], c])[-1]) for c in range(10)]
    assert abs(sum(last) - 1) < 1e-9
    blank = np.zeros((10, 500), int)
    assert np.allclose(nats(blank, y), np.log(10))
    base = rng.normal(1, 1, 4000)
    assert decide({'kept': base, 'b': base - .05 + rng.normal(0, 1.5, 4000)}) == 'kept'           # better, but within 3 s.e.
    assert decide({'kept': base, 'b': base - .3 + rng.normal(0, 1, 4000), 'c': base - .5 + rng.normal(0, 1, 4000)}) == 'c'
    assert decide({'kept': base, 'b': base + .3 + rng.normal(0, 1, 4000)}) == 'kept'
    close = {'kept': base, 'b': base - .03 + rng.normal(0, .1, 4000)}                              # 19 s.e., but only 120 nats
    assert ahead(close['b'], base)[1] > 3 and decide(close) == 'kept' and decide(close, least=100) == 'b'
    assert decide({'kept': base, 'b': base - .3, 'c': base - .5}, shown=('c',)) == 'b'
    asked = []
    make = lambda name, S: (lambda t: (asked.append((name, t)), lambda X: S)[1])
    who, _ = trial([('kept', make('kept', blank), 0), ('b', make('b', good), 5)], (None, y), 10)
    assert who == 'b' and asked == [('kept', 10), ('b', 15)]
    print('trial.py: check passed')
