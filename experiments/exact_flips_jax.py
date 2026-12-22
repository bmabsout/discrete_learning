"""
JAX version of exact_flips.py, plus training with percentage-based flipping.
See exact_flips.py for why the exact single-flip effects are cheap to compute.

jit needs fixed shapes, but the number of (image, neuron) pairs sitting on their
threshold varies. So we reserve room for a fraction `room` of all pairs and also
return the largest fraction needed. If that exceeds `room`, results are invalid:
exact_flip_effects retries with more room, and training stops with an error.

  python exact_flips_jax.py check
  python exact_flips_jax.py time
  python exact_flips_jax.py train --signal window --ratio 0.0003
  python exact_flips_jax.py train --constant --sure 2.5 --ratio 0.001 --sizes 784 256 256 10
  python exact_flips_jax.py train --signal exact --sizes 784 256 256 10
"""
import argparse
import gzip
import math
import os
import time
import urllib.request
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


# ---------------------------------------------------------------- network

def init(key, sizes):
    """Weights in {0, 1}, one (outputs, inputs) array per layer"""
    keys = jax.random.split(key, len(sizes) - 1)
    return [jax.random.bernoulli(k, 0.5, (o, i)).astype(float)
            for k, i, o in zip(keys, sizes, sizes[1:])]


def threshold(W):
    return W.shape[1] // 2


def logit_scale(weights):
    return weights[-1].shape[1] ** -0.5


def forward(weights, X):
    """Inputs and XOR counts of every layer. The last counts, scaled, are the logits"""
    inputs, sums = [X], []
    for l, W in enumerate(weights):
        sums.append(inputs[-1] @ (1 - 2 * W).T + W.sum(1))
        if l < len(weights) - 1:
            inputs.append((sums[-1] >= threshold(W)).astype(X.dtype))
    return inputs, sums


def cross_entropy(logits, Y):
    return jax.nn.logsumexp(logits, -1) - jnp.take_along_axis(logits, Y[..., None], -1)[..., 0]


def mean_loss(weights, X, Y):
    return cross_entropy(forward(weights, X)[1][-1] * logit_scale(weights), Y).mean()


# ---------------------------------------------------------------- signals
# Both return, per layer, the (predicted) change of the mean loss for flipping
# each weight, and the fraction of (image, neuron) pairs that had to be computed.

def spread_to_weights(X, W, up, down):
    """up / down (images, neurons): loss change if the sum moves by +1 / -1"""
    both, diff = (up + down).sum(0), up - down
    return 0.5 * (both[:, None] + (1 - 2 * W) * (diff.T @ (1 - 2 * X))) / len(X)


def neuron_flip_effect(weights, inputs, sums, Y, base, layer, image, unit):
    """Loss change on image[k] when neuron unit[k] of this layer flips"""
    old = inputs[layer + 1][image, unit]
    move = (1 - 2 * old)[:, None] * (1 - 2 * weights[layer + 1][:, unit].T)
    for l in range(layer + 1, len(weights) - 1):
        new = (sums[l][image] + move >= threshold(weights[l])).astype(move.dtype)
        move = (new - inputs[l + 1][image]) @ (1 - 2 * weights[l + 1]).T
    logits = (sums[-1][image] + move) * logit_scale(weights)
    return cross_entropy(logits, Y[image]) - base[image]


def exact_signal(weights, X, Y, room):
    inputs, sums = forward(weights, X)
    scale = logit_scale(weights)
    base = cross_entropy(sums[-1] * scale, Y)
    result, needed = [], jnp.zeros(())
    for l, W in enumerate(weights[:-1]):
        s, T = sums[l], threshold(W)
        near = (s == T - 1) | (s == T)
        size = min(near.size, math.ceil(room * near.size))
        image, unit = jnp.nonzero(near, size=size, fill_value=0)
        used = jnp.arange(size) < near.sum()  # the rest is padding
        value = neuron_flip_effect(weights, inputs, sums, Y, base, l, image, unit)
        effect = jnp.zeros_like(s).at[image, unit].add(jnp.where(used, value, 0))
        result.append(spread_to_weights(inputs[l], W, effect * (s < T), effect * (s >= T)))
        needed = jnp.maximum(needed, near.mean())
    # Output layer: a weight moves one logit by one step, on every image
    step = scale * jnp.eye(sums[-1].shape[1])
    moved = [cross_entropy((sums[-1] * scale)[:, None] + d * step, Y[:, None].repeat(len(step), 1))
             - base[:, None] for d in (1, -1)]
    result.append(spread_to_weights(inputs[-1], weights[-1], *moved))
    return result, needed


def window_signal(weights, X, Y, sigma, spread=0.):
    """
    Backprop with a Gaussian window of width sigma around each threshold. A count of
    n random bits varies by sqrt(n) / 2, so with `spread` the width is that many of
    these units instead, which keeps the window in proportion for any layer width.
    """
    inputs, sums = forward(weights, X)
    scale = logit_scale(weights)
    G = (jax.nn.softmax(sums[-1] * scale) - jax.nn.one_hot(Y, sums[-1].shape[1])) * scale
    result = []
    for l in reversed(range(len(weights))):
        W = weights[l]
        result.append((1 - 2 * W) * (G.T @ (1 - 2 * inputs[l])) / len(X))
        if l:
            u = sums[l - 1] - threshold(weights[l - 1]) + 0.5
            width = spread * weights[l - 1].shape[1] ** 0.5 / 2 if spread else sigma
            G = (G @ (1 - 2 * W)) * jax.scipy.stats.norm.pdf(u, scale=width)
    return result[::-1], jnp.zeros(())


_exact_jit = jax.jit(exact_signal, static_argnames='room')


def exact_flip_effects(weights, X, Y, room=0.125):
    """Exact change of the mean loss for flipping each weight alone"""
    while True:
        result, needed = _exact_jit(weights, X, Y, room=room)
        if needed <= room:
            return result
        room = min(1., 2 * room)


# ---------------------------------------------------------------- training

def flip_top(W, M, V, P, momentum, ratio, max_ratio, sure):
    """
    Flip the fraction `ratio` of weights whose flip should help most. A plain
    percentage never stops flipping, even when only noise is left. With `sure`, the
    votes for a flip must also agree over time: their total M has to stand that many
    standard deviations above what uncorrelated votes of the same size would give.
    """
    M = momentum * M + P
    V = momentum ** 2 * V + P ** 2  # variance of M if the votes were independent noise
    k_max = max(1, round(max_ratio * W.size))
    gain, index = jax.lax.top_k(-M.ravel(), k_max)
    k = jnp.maximum(1, jnp.round(ratio * W.size))
    chosen = (jnp.arange(k_max) < k) & (gain > 0) & (gain >= sure * jnp.sqrt(V.ravel()[index]))
    flip = jnp.zeros(W.size, bool).at[index].set(chosen).reshape(W.shape)
    return jnp.where(flip, 1 - W, W), jnp.where(flip, 0, M), V


@partial(jax.jit, static_argnames=('signal', 'max_ratio', 'momentum'))
def train_epoch(weights, momenta, variances, X, Y, batches, ratios, sure, signal, max_ratio, momentum):
    def step(state, batch):
        weights, momenta, variances = state
        index, ratio = batch
        P, needed = signal(weights, X[index], Y[index])
        new = [flip_top(W, M, V, p, momentum, ratio, max_ratio, sure)
               for W, M, V, p in zip(weights, momenta, variances, P)]
        flips = sum(jnp.abs(a[0] - b).sum() for a, b in zip(new, weights))
        return tuple(map(list, zip(*new))), (needed, flips)
    state, (needed, flips) = jax.lax.scan(step, (weights, momenta, variances), (batches, ratios))
    return *state, needed.max(), flips.mean()


@jax.jit
def accuracy(weights, X, Y):
    return (forward(weights, X)[1][-1].argmax(1) == Y).mean()


def load_mnist(root):
    """Reads the files torchvision leaves in root, or downloads them there"""
    folder = os.path.join(root, 'MNIST', 'raw')
    os.makedirs(folder, exist_ok=True)

    def read(name, header):
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            url = f'https://ossci-datasets.s3.amazonaws.com/mnist/{name}.gz'
            with urllib.request.urlopen(url) as r:
                content = gzip.decompress(r.read())
            with open(path, 'wb') as f:
                f.write(content)
        return np.fromfile(path, np.uint8)[header:]

    images = lambda n: jnp.asarray(read(f'{n}-images-idx3-ubyte', 16).reshape(-1, 784) > 127, jnp.float32)
    labels = lambda n: jnp.asarray(read(f'{n}-labels-idx1-ubyte', 8), jnp.int32)
    X, Y = images('train'), labels('train')
    return (X[:50000], Y[:50000]), (X[50000:], Y[50000:]), (images('t10k'), labels('t10k'))


def train(args):
    (X, Y), val, test = load_mnist(args.data)
    key, k = jax.random.split(jax.random.key(args.seed))
    weights = init(k, args.sizes)
    momenta = [jnp.zeros_like(W) for W in weights]
    variances = [jnp.zeros_like(W) for W in weights]
    if args.noise:  # replace this share of the training labels with random ones
        key, a, b = jax.random.split(key, 3)
        Y = jnp.where(jax.random.bernoulli(a, args.noise, Y.shape), jax.random.randint(b, Y.shape, 0, 10), Y)
    signal = (partial(exact_signal, room=args.room) if args.signal == 'exact'
              else partial(window_signal, sigma=args.window, spread=args.spread))
    steps = len(X) // args.batch
    print(f'signal={args.signal} sizes={args.sizes} window={f"{args.spread:g} spreads" if args.spread else args.window} ratio={args.ratio:g} momentum={args.momentum:g} '
          f'sure={args.sure:g} constant={args.constant} noise={args.noise:g} seed={args.seed}')
    for epoch in range(args.epochs):
        start = time.perf_counter()
        key, k = jax.random.split(key)
        batches = jax.random.permutation(k, len(X))[:steps * args.batch].reshape(steps, -1)
        # By default the flipped fraction shrinks linearly to 0 over the whole run
        done = (epoch * steps + jnp.arange(steps)) / (args.epochs * steps)
        ratios = args.ratio * (jnp.ones(steps) if args.constant else 1 - done)
        weights, momenta, variances, needed, flips = train_epoch(
            weights, momenta, variances, X, Y, batches, ratios, args.sure, signal, args.ratio, args.momentum)
        if needed > args.room:
            raise SystemExit(f'{needed:.0%} of neurons were on their threshold, rerun with a larger --room')
        print(f'  epoch {epoch + 1}: validation {100 * accuracy(weights, *val):.1f}% '
              f'{flips:.0f} flips per step ({time.perf_counter() - start:.1f} s)', flush=True)
    print(f'  train {100 * accuracy(weights, X[:10000], Y[:10000]):.1f}% test {100 * accuracy(weights, *test):.1f}%')


# ---------------------------------------------------------------- checks

def check():
    jax.config.update('jax_enable_x64', True)
    key = jax.random.key(0)

    @jax.jit
    def brute_force(weights, X, Y):
        base, out = mean_loss(weights, X, Y), []
        for l, W in enumerate(weights):
            def flipped(i):
                new = W.ravel().at[i].set(1 - W.ravel()[i]).reshape(W.shape)
                return mean_loss(weights[:l] + [new] + weights[l + 1:], X, Y) - base
            out.append(jax.vmap(flipped)(jnp.arange(W.size)).reshape(W.shape))
        return out

    for sizes in ([20, 15, 5], [20, 15, 15, 5], [20, 15, 15, 15, 5], [20, 15, 15, 15, 15, 5]):
        worst, tried = 0., 0
        for _ in range(5):
            key, a, b, c = jax.random.split(key, 4)
            weights = init(a, sizes)
            X = jax.random.bernoulli(b, 0.5, (16, sizes[0])).astype(float)
            Y = jax.random.randint(c, (16,), 0, sizes[-1])
            for E, true in zip(exact_flip_effects(weights, X, Y), brute_force(weights, X, Y)):
                worst, tried = max(worst, float(jnp.abs(E - true).max())), tried + E.size
        print(f'{len(sizes) - 1} layers: {tried} flips tried one by one, largest disagreement {worst:.1e}')
        assert worst < 1e-12


def timing():
    def clock(f):
        jax.block_until_ready(f())  # compile first
        best = math.inf
        for _ in range(5):
            start = time.perf_counter()
            jax.block_until_ready(f())
            best = min(best, time.perf_counter() - start)
        return 1e3 * best

    window = jax.jit(partial(window_signal, sigma=8.))
    print(f'batch of 64, random weights and inputs, on {jax.devices()[0].platform}')
    for h in (256, 1024):
        for depth in (2, 4):
            a, b, c = jax.random.split(jax.random.key(h + depth), 3)
            weights = init(a, [784] + [h] * (depth - 1) + [10])
            X = jax.random.bernoulli(b, 0.5, (64, 784)).astype(float)
            Y = jax.random.randint(c, (64,), 0, 10)
            back, exact = clock(lambda: window(weights, X, Y)), clock(lambda: exact_flip_effects(weights, X, Y))
            print(f'{depth} layers, width {h:4}: {sum(W.size for W in weights):8} weights | '
                  f'backprop {back:6.1f} ms | exact {exact:6.1f} ms ({exact / back:.1f}x)')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'time', 'train'])
    p.add_argument('--signal', default='window', choices=['window', 'exact'])
    p.add_argument('--sizes', type=int, nargs='+', default=[784, 256, 10])
    p.add_argument('--window', type=float, default=8.)
    p.add_argument('--spread', type=float, default=0., help='window width in units of sqrt(inputs) / 2, replaces --window')
    p.add_argument('--ratio', type=float, default=0.0003, help='fraction of weights to flip per step')
    p.add_argument('--sure', type=float, default=0., help='only flip when votes are this many standard deviations above noise')
    p.add_argument('--constant', action='store_true', help='keep the ratio constant instead of shrinking it to 0')
    p.add_argument('--noise', type=float, default=0., help='share of training labels to randomize')
    p.add_argument('--momentum', type=float, default=0.99)
    p.add_argument('--room', type=float, default=0.25, help='share of (image, neuron) pairs to reserve')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--data', default='../data')
    args = p.parse_args()
    {'check': check, 'time': timing, 'train': lambda: train(args)}[args.mode]()


if __name__ == '__main__':
    main()
