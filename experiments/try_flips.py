"""
Learning by really trying flips, instead of predicting their effect with a backward pass.

Flipping one weight only changes the count of one neuron. So we keep all counts for the
current images and update just what moved: most flips cross no threshold and cost a few
operations per image. Every flip is judged after all earlier ones, so flips that would
spoil each other are never made together.

  random    try random weights, keep a flip if the loss on the current images drops
  signal    try the weights that the smoothed backward pass ranks best, keep likewise
  trust     make the flips that the backward pass ranks best without trying them
            (this is exact_flips_jax.py, here for comparison)

  python try_flips.py check
  python try_flips.py cost       what does a training step spend its time on?
  python try_flips.py train --propose random --seconds 60
"""
import argparse
import math
import time

import numpy as np
from numba import njit

import exact_flips_jax as base


@njit(cache=True, fastmath=True)
def losses(s2, y, scale, out):
    for i in range(len(y)):
        top = s2[i].max()
        z = 0.
        for c in range(s2.shape[1]):
            z += math.exp((s2[i, c] - top) * scale)
        out[i] = math.log(z) + (top - s2[i, y[i]]) * scale


@njit(cache=True, fastmath=True)
def counts(X, W, out):
    """X (inputs, images) and W (inputs, neurons) in {0, 1}: number of XORs, (neurons, images)"""
    out[:] = 0
    for i in range(X.shape[0]):
        for j in range(W.shape[1]):
            w = W[i, j]
            for b in range(X.shape[1]):
                out[j, b] += X[i, b] ^ w


@njit(cache=True, fastmath=True)
def try_flips(order, X, y, W1, W2, s1, h, s2, loss, need):
    """
    order: weights to try, numbered through both layers. Keeps a flip if the summed loss
    drops by more than `need`. Updates everything in place, returns flips made and crossings.
    """
    n1, nh, B, nc = W1.shape[0], W1.shape[1], X.shape[1], W2.shape[1]
    half, scale = n1 // 2, nh ** -.5
    row, new_loss, touched = np.empty(nc, np.int16), np.empty(B, np.float64), np.empty(B, np.int64)
    step = np.empty((nh, nc), np.int16)
    for j in range(nh):
        for c in range(nc):
            step[j, c] = 1 - 2 * W2[j, c]
    made = crossed = 0
    for f in order:
        if f < n1 * nh:
            i, j = f // nh, f % nh
            up, n = 1 - 2 * int(W1[i, j]), 0
            # The count moves by +1 or -1, the output changes only at the threshold
            for b in range(B):
                d = up * (1 - 2 * int(X[i, b]))
                touched[n] = b
                n += (s1[j, b] == half - 1 and d == 1) or (s1[j, b] == half and d == -1)
            crossed += n
            change = 0.
            for t in range(n):
                b = touched[t]
                sign, top = 1 - 2 * int(h[j, b]), -32768
                for c in range(nc):
                    row[c] = s2[b, c] + sign * step[j, c]
                    top = max(top, row[c])
                z = 0.
                for c in range(nc):
                    z += math.exp((row[c] - top) * scale)
                new_loss[t] = math.log(z) + (top - row[y[b]]) * scale
                change += new_loss[t] - loss[b]
            if n and change < -need:
                made += 1
                W1[i, j] ^= 1
                for b in range(B):
                    s1[j, b] += up * (1 - 2 * int(X[i, b]))
                for t in range(n):
                    b = touched[t]
                    sign = 1 - 2 * int(h[j, b])
                    for c in range(nc):
                        s2[b, c] += sign * step[j, c]
                    h[j, b] ^= 1
                    loss[b] = new_loss[t]
        else:
            g = f - n1 * nh
            j, c = g // nc, g % nc
            up, change = 1 - 2 * int(W2[j, c]), 0.
            for b in range(B):
                s2[b, c] += up * (1 - 2 * int(h[j, b]))
            losses(s2, y, scale, new_loss)
            for b in range(B):
                change += new_loss[b] - loss[b]
            if change < -need:
                made += 1
                W2[j, c] ^= 1
                step[j, c] = -step[j, c]
                loss[:] = new_loss
            else:
                for b in range(B):
                    s2[b, c] -= up * (1 - 2 * int(h[j, b]))
    return made, crossed


def prepare(X, y, W1, W2):
    s1 = np.empty((W1.shape[1], X.shape[1]), np.int16)
    counts(X, W1, s1)
    h = (s1 >= W1.shape[0] // 2).astype(np.uint8)
    s2 = np.empty((W2.shape[1], X.shape[1]), np.int16)
    counts(h, W2, s2)
    s2, loss = np.ascontiguousarray(s2.T), np.empty(X.shape[1])
    losses(s2, y, W1.shape[1] ** -.5, loss)
    return s1, h, s2, loss


def accuracy(data, W1, W2):
    return 100 * np.mean(np.concatenate([prepare(data[0][:, i:i + 1000], data[1][i:i + 1000], W1, W2)[2].argmax(1)
                                         for i in range(0, len(data[1]), 1000)]) == data[1])


def check():
    rng = np.random.default_rng(0)
    X, y = rng.integers(0, 2, (40, 300)).astype(np.uint8), rng.integers(0, 5, 300)
    W1, W2 = rng.integers(0, 2, (40, 30)).astype(np.uint8), rng.integers(0, 2, (30, 5)).astype(np.uint8)
    s1, h, s2, loss = prepare(X, y, W1, W2)
    before = loss.sum()
    made, crossed = try_flips(rng.integers(0, 40 * 30 + 150, 20000), X, y, W1, W2, s1, h, s2, loss, 0.)
    fresh = prepare(X, y, W1, W2)
    assert all(np.allclose(a, b) for a, b in zip((s1, h, s2, loss), fresh))
    print(f'{made} flips made in 20000 tries, loss {before / 300:.3f} -> {loss.mean():.3f}. '
          'Counts, outputs and losses equal a fresh forward pass')


def train(args):
    import jax
    import jax.numpy as jnp
    sets = [(np.ascontiguousarray(np.asarray(X).astype(np.uint8).T), np.asarray(Y).astype(np.int64)) for X, Y in base.load_mnist(args.data)]
    (X, Y), val, test = sets
    rng = np.random.default_rng(args.seed)
    nh = args.hidden
    W1, W2 = rng.integers(0, 2, (784, nh)).astype(np.uint8), rng.integers(0, 2, (nh, 10)).astype(np.uint8)
    signal = jax.jit(lambda a, b, x, y: base.window_signal([a, b], x, y, 8.)[0])
    M = [np.zeros((nh, 784), np.float32), np.zeros((10, nh), np.float32)]

    def ranked(index, k):
        """The k weights whose flip the backward pass, averaged over time, likes best"""
        P = signal(jnp.asarray(W1.T, jnp.float32), jnp.asarray(W2.T, jnp.float32), jnp.asarray(X[:, index].T, jnp.float32), jnp.asarray(Y[index]))
        for l in (0, 1):
            M[l] *= args.momentum
            M[l] += np.asarray(P[l])
        score = np.concatenate([M[0].T.ravel(), M[1].T.ravel()])
        best = np.argpartition(score, k)[:k]
        return best[np.argsort(score[best])]
    # Compile before the clock starts
    index = np.arange(args.batch)
    try_flips(np.array([0, 784 * nh]), X[:, index], Y[index], W1.copy(), W2.copy(), *prepare(X[:, index], Y[index], W1, W2), 0.)
    ranked(index, 10)
    M = [np.zeros_like(m) for m in M]
    clock = tries = made = crossed = rounds = 0
    marks, report = [args.seconds * f for f in (.05, .1, .25, .5, 1)], []
    while marks:
        start = time.perf_counter()
        index = rng.choice(len(Y), args.batch, replace=False)
        x, y = np.ascontiguousarray(X[:, index]), Y[index]
        state = prepare(x, y, W1, W2)
        if args.propose == 'random':
            order = rng.integers(0, W1.size + W2.size, args.tries)
        else:
            order = ranked(index, args.tries)
        a, b = try_flips(order, x, y, W1, W2, *state, args.need * args.batch * (1 if args.constant else clock / args.seconds))
        if args.propose == 'signal':  # a weight that was tried starts collecting evidence again
            for l, sel in ((0, order[order < W1.size]), (1, order[order >= W1.size] - W1.size)):
                m = M[l].T.ravel()
                m[sel] = 0
                M[l] = m.reshape(M[l].T.shape).T.copy()
        clock += time.perf_counter() - start
        tries, made, crossed, rounds = tries + len(order), made + a, crossed + b, rounds + 1
        if clock >= marks[0]:
            report.append(f'{marks.pop(0):.0f}s {accuracy(val, W1, W2):.1f}')
    print(f'{args.propose:6} hidden={nh} batch={args.batch} tries={args.tries} need={args.need:g} | val ' + ' '.join(report)
          + f' | train {accuracy((X[:, :10000], Y[:10000]), W1, W2):.1f}' + (f' | test {accuracy(test, W1, W2):.2f}' if args.test else '')
          + f' | {tries / clock / 1e3:.0f}k tries/s, {100 * made / tries:.2f}% kept, {crossed / tries / args.batch * 100:.1f}% of images cross, {rounds} batches', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'train'])
    p.add_argument('--propose', default='random', choices=['random', 'signal'])
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--batch', type=int, default=1000, help='images a flip is judged on')
    p.add_argument('--tries', type=int, default=20000, help='flips to try before taking new images')
    p.add_argument('--need', type=float, default=0., help='loss drop per image a flip must reach, growing to this value')
    p.add_argument('--constant', action='store_true', help='use --need from the start')
    p.add_argument('--momentum', type=float, default=.9)
    p.add_argument('--seconds', type=float, default=60.)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--test', action='store_true')
    p.add_argument('--data', default='../data')
    args = p.parse_args()
    check() if args.mode == 'check' else train(args)
