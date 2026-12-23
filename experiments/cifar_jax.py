"""
CIFAR-10 with Boolean convolutions, trained by flipping bits.

Everything between the input and the 10 output counts is Boolean or a small integer:
  input      every colour value becomes `levels` bits: is it above 1/9, 2/9, ... (a thermometer)
  neuron     counts the XORs of a 3x3 patch with its 1-bit weights
  pooling    the largest count of a 2x2 square. After the threshold this equals the OR
             of the four outputs, but the signal goes to the neuron nearest to firing
  threshold  one learned integer per channel
  update     flip the top fraction of the weights whose votes are consistent

  python cifar_jax.py check
  python cifar_jax.py train --layers 64 64p 128 128p 256 256p
  python cifar_jax.py train --method latent    1-bit weights, trained through hidden real weights
  python cifar_jax.py train --method real      ordinary weights and ReLU, same layers and inputs
  python cifar_jax.py predict                  signal against the true effect of single flips

A layer is its number of channels, with p for pooling and r to add its input count (skip).
"""
import argparse
import os
import tarfile
import time
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np

import exact_flips_jax as base
from activations_jax import BANKS, activate


# ---------------------------------------------------------------- data

def load(root):
    folder = os.path.join(root, 'cifar', 'cifar-10-batches-bin')
    if not os.path.isdir(folder):
        os.makedirs(os.path.dirname(folder), exist_ok=True)
        archive = os.path.join(os.path.dirname(folder), 'cifar-10-binary.tar.gz')
        if not os.path.exists(archive):  # 170 MB, and the server can be slow
            print('downloading CIFAR-10', flush=True)
            urllib.request.urlretrieve('https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz', archive + '.part')
            os.replace(archive + '.part', archive)
        with tarfile.open(archive) as t:
            t.extractall(os.path.dirname(folder), filter='data')

    def read(names):
        raw = np.concatenate([np.fromfile(os.path.join(folder, n), np.uint8).reshape(-1, 3073) for n in names])
        return raw[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), raw[:, 0].astype(np.int32)
    X, Y = read([f'data_batch_{i}.bin' for i in range(1, 6)])
    return (X[:45000], Y[:45000]), (X[45000:], Y[45000:]), read(['test_batch.bin'])


def augment(rng, X):
    """Random left-right mirroring and shifts by up to 4 pixels"""
    n = len(X)
    X = np.where(rng.random(n)[:, None, None, None] < .5, X[:, :, ::-1], X)
    X = np.pad(X, ((0, 0), (4, 4), (4, 4), (0, 0)), mode='reflect')
    dy, dx = rng.integers(0, 9, (2, n))
    rows, cols = dy[:, None] + np.arange(32), dx[:, None] + np.arange(32)
    return X[np.arange(n)[:, None, None], rows[:, :, None], cols[:, None, :]]


def encode(X, levels):
    cuts = 256 * (jnp.arange(levels) + 1) / (levels + 1)
    return (X[..., None] > cuts).reshape(*X.shape[:3], -1).astype(jnp.float32)


# ---------------------------------------------------------------- network

def parse(layers):
    return [(int(l.rstrip('pr')), 'p' in l, 'r' in l) for l in layers]


def shapes(spec, levels):
    out, c, side = [], 3 * levels, 32
    for width, pool, _ in spec:
        out.append((3, 3, c, width))
        c, side = width, side // 2 if pool else side
    return out + [(side * side * c, 10)]


def fan_in(W):
    return int(np.prod(W.shape[:-1]))


def conv(a, W):
    return jax.lax.conv_general_dilated(a, W, (1, 1), 'SAME', dimension_numbers=('NHWC', 'HWIO', 'NHWC'))


def pool(s):
    return jax.lax.reduce_window(s, -jnp.inf, jax.lax.max, (1, 2, 2, 1), (1, 2, 2, 1), 'VALID')


def forward(weights, T, a, spec, signs, window):
    """a: input bits. Returns logits, and the counts and outputs of the hidden layers"""
    counts, outputs, last = [], [], None
    for W, t, (_, pooled, skip) in zip(weights, T, spec):
        s = conv(a, 1 - 2 * W) + W.sum((0, 1, 2))
        if skip and last is not None and last.shape == s.shape:
            s = s + last
        if pooled:
            s = pool(s)
        last = s
        flat = s.reshape(-1, s.shape[-1])
        a = activate(signs, flat, t, jnp.asarray(window * fan_in(W) ** .5 / 2)).reshape(s.shape)
        counts.append(flat)
        outputs.append(a)
    W = weights[-1]
    s = a.reshape(len(a), -1) @ (1 - 2 * W) + W.sum(0)
    return s * fan_in(W) ** -.5, (counts, outputs)


def forward_real(p, a, spec):
    last = None
    for (W, b), (_, pooled, skip) in zip(p, spec):
        s = conv(a, W) + b
        if skip and last is not None and last.shape == s.shape:
            s = s + last
        last = s = pool(s) if pooled else s
        a = jax.nn.relu(s)
    return a.reshape(len(a), -1) @ p[-1][0] + p[-1][1]


def init(key, spec, levels):
    sizes = shapes(spec, levels)
    return [jax.random.bernoulli(k, .5, z).astype(jnp.float32) for k, z in zip(jax.random.split(key, len(sizes)), sizes)]


def calibrate(weights, a, spec, offsets, signs, window):
    """Centre every channel on its average count, one layer after the other"""
    spread = [fan_in(W) ** .5 / 2 for W in weights[:-1]]
    around = lambda c, u: jnp.stack([jnp.round(c) + jnp.round(o * u) for o in offsets])
    T = [around(jnp.full(W.shape[-1], fan_in(W) / 2), u) for W, u in zip(weights, spread)]
    for l, u in enumerate(spread):
        T[l] = around(forward(weights, T, a, spec, signs, window)[1][0][l].mean(0), u)
    return T


# ---------------------------------------------------------------- training

def move_thresholds(T, M, G, momentum, fraction, rate):
    """The thresholds with the strongest signal move by one count"""
    new = []
    for t, m, g in zip(T, M, G):
        m = momentum * m + g.sum(0, keepdims=True) * jnp.ones_like(g)
        k = max(1, round(fraction * m.size))
        bar = jax.lax.top_k(jnp.abs(m).ravel(), k)[0][jnp.clip(jnp.ceil(k * rate).astype(int) - 1, 0, k - 1)]
        go = (jnp.abs(m) >= bar) & (m != 0)
        new.append((t - jnp.sign(m) * go, jnp.where(go, 0, m)))
    return map(list, zip(*new))


def adam(p, g, m, v, t, lr):
    m = jax.tree.map(lambda a, b: .9 * a + .1 * b, m, g)
    v = jax.tree.map(lambda a, b: .999 * a + .001 * b * b, v, g)
    p = jax.tree.map(lambda q, a, b: q - lr * a / (1 - .9 ** t) / (jnp.sqrt(b / (1 - .999 ** t)) + 1e-8), p, m, v)
    return p, m, v


def build(args, key, first):
    """Returns the starting state, step(state, x, y, time left, t) and logits(state, x)"""
    spec = parse(args.layers)
    zeros = lambda tree: jax.tree.map(jnp.zeros_like, tree)
    offsets, signs = map(tuple, BANKS[args.act])
    bits = lambda x: encode(x, args.levels)
    loss_of = lambda logits, y: base.cross_entropy(logits, y).mean()

    if args.method == 'real':
        sizes = shapes(spec, args.levels)
        p = [(jax.random.normal(k, z) * (2 / np.prod(z[:-1])) ** .5, jnp.zeros(z[-1]))
             for k, z in zip(jax.random.split(key, len(sizes)), sizes)]

        def step(state, x, y, left, t):
            p, m, v = state
            value, g = jax.value_and_grad(lambda p: loss_of(forward_real(p, bits(x), spec), y))(p)
            return adam(p, g, m, v, t, args.lr * left), value
        return (p, zeros(p), zeros(p)), step, lambda state, x: forward_real(state[0], bits(x), spec)

    weights = init(key, spec, args.levels)
    T = calibrate(weights, bits(first), spec, offsets, signs, args.window)
    run = lambda W, T, x: forward(W, T, bits(x), spec, signs, args.window)[0]
    grads = lambda W, T, x, y: jax.value_and_grad(lambda W, T: loss_of(run(W, T, x), y), (0, 1))(W, T)

    if args.method == 'latent':
        hidden = [(W * 2 - 1) * .1 for W in weights]  # a weight is 1 where its hidden value is positive
        binary = lambda H: [(h > 0).astype(jnp.float32) for h in H]

        def step(state, x, y, left, t):
            H, m, v, T, MT = state
            value, (GW, GT) = grads(binary(H), T, x, y)
            H, m, v = adam(H, GW, m, v, t, args.lr * left)
            T, MT = move_thresholds(T, MT, GT, args.momentum, args.move, left)
            return ([jnp.clip(h, -1, 1) for h in H], m, v, T, MT), value
        return (hidden, zeros(hidden), zeros(hidden), T, zeros(T)), step, lambda s, x: run(binary(s[0]), s[3], x)

    def step(state, x, y, left, t):
        W, M, V, T, MT = state
        value, (GW, GT) = grads(W, T, x, y)
        new = [base.flip_top(w, m, v, g * (1 - 2 * w), args.momentum, args.ratio * left, args.ratio, args.sure)
               for w, m, v, g in zip(W, M, V, GW)]
        W, M, V = map(list, zip(*new))
        T, MT = move_thresholds(T, MT, GT, args.momentum, args.move, left)
        return (W, M, V, T, MT), value
    return (weights, zeros(weights), zeros(weights), T, zeros(T)), step, lambda s, x: run(s[0], s[3], x)


def train(args, report=True):
    (X, Y), val, test = load(args.data)
    if args.images:
        X, Y = X[:args.images], Y[:args.images]
    key, rng = jax.random.key(args.seed), np.random.default_rng(args.seed)
    state, step, logits = build(args, key, jnp.asarray(X[:256]))
    step, answers = jax.jit(step), jax.jit(lambda s, x: logits(s, x).argmax(1))
    accuracy = lambda x, y: 100 * np.mean([np.asarray(answers(state, x[i:i + 500])) == y[i:i + 500] for i in range(0, len(x), 500)])
    n = len(X) // args.batch
    history, start = [], time.perf_counter()
    for epoch in range(args.epochs):
        order, total = rng.permutation(len(X))[:n * args.batch].reshape(n, -1), 0.
        for i, index in enumerate(order):
            x = augment(rng, X[index]) if args.augment else X[index]
            done = epoch * n + i
            state, value = step(state, x, Y[index], 1 - done / (args.epochs * n), done + 1.)
            total += value
        history.append(accuracy(*val))
        if args.verbose:
            print(f'  epoch {epoch + 1}: loss {total / n:.3f} validation {history[-1]:.1f}% ({time.perf_counter() - start:.0f} s)', flush=True)
    if report:
        print(f"{args.method:6} {' '.join(args.layers)} act={args.act} w={args.window:g} levels={args.levels} ratio={args.ratio:g} "
              f"sure={args.sure:g} momentum={args.momentum:g} lr={args.lr:g} aug={args.augment:d} batch={args.batch} epochs={args.epochs} seed={args.seed} | val "
              + ' '.join(f'{h:.1f}' for h in history) + f' | train {accuracy(X[:5000], Y[:5000]):.1f}'
              + (f' | test {accuracy(*test):.2f}' if args.test else '') + f' | {time.perf_counter() - start:.0f} s', flush=True)
    return state, val


# ---------------------------------------------------------------- checks

def check():
    rng = np.random.default_rng(0)
    a, W = rng.integers(0, 2, (2, 6, 6, 5)), rng.integers(0, 2, (3, 3, 5, 4))
    want, padded = np.zeros((2, 6, 6, 4), int), np.pad(a, ((0, 0), (1, 1), (1, 1), (0, 0)))
    for y in range(6):
        for x in range(6):
            want[:, y, x] = (padded[:, y:y + 3, x:x + 3, :, None] ^ W).sum((1, 2, 3))
    got = conv(jnp.asarray(a, jnp.float32), 1 - 2 * jnp.asarray(W, jnp.float32)) + W.sum((0, 1, 2))
    print('XOR convolution equals counting XORs one by one:', bool((got == want).all()))
    s = jnp.asarray(got)
    print('threshold of the largest count equals OR of the thresholds:',
          bool(((pool(s) >= 23) == pool((s >= 23).astype(jnp.float32)).astype(bool)).all()))
    assert (got == want).all()


def predict(args, probes=48):
    """After training: how well does the signal predict the real effect of single flips?"""
    state, (X, Y) = train(args)
    W, T, spec = state[0], state[3], parse(args.layers)
    signs = tuple(BANKS[args.act][1])
    X, Y = encode(jnp.asarray(X[:1000]), args.levels), jnp.asarray(Y[:1000])
    loss = jax.jit(lambda W: base.cross_entropy(forward(W, T, X, spec, signs, args.window)[0], Y).mean())
    G, before = jax.jit(jax.grad(loss))(W), loss(W)
    rng = np.random.default_rng(0)
    print('Signal against the true loss change of single flips, 1000 validation images')
    for l, w in enumerate(W):
        P = np.asarray(G[l] * (1 - 2 * w)).ravel()
        index = rng.choice(P.size, probes, replace=False)
        true = np.array([float(loss(W[:l] + [w.ravel().at[i].set(1 - w.ravel()[i]).reshape(w.shape)] + W[l + 1:]) - before) for i in index])
        print(f'  layer {l + 1} {w.shape}: correlation {np.corrcoef(P[index], true)[0, 1]:.2f}, right direction '
              f'{100 * np.mean(np.sign(P[index]) == np.sign(true)):.0f}%', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'train', 'predict'])
    p.add_argument('--method', default='flip', choices=['flip', 'latent', 'real'])
    p.add_argument('--layers', nargs='+', default=['32', '32p', '64', '64p', '128', '128p'])
    p.add_argument('--act', default='relu2', choices=list(BANKS))
    p.add_argument('--levels', type=int, default=8, help='bits per colour value')
    p.add_argument('--window', type=float, default=1., help='smoothing width in units of sqrt(inputs) / 2')
    p.add_argument('--ratio', type=float, default=.003, help='largest fraction of weights to flip per step')
    p.add_argument('--sure', type=float, default=1., help='see exact_flips_jax.flip_top')
    p.add_argument('--move', type=float, default=.05, help='fraction of thresholds to move per step')
    p.add_argument('--momentum', type=float, default=.99)
    p.add_argument('--lr', type=float, default=.003, help='for the methods with real weights. latent does best near 0.01')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--images', type=int, default=0, help='train on the first so many images only')
    p.add_argument('--augment', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--test', action='store_true', help='also report test accuracy')
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--data', default='../data')
    args = p.parse_args()
    {'check': check, 'train': lambda: train(args), 'predict': lambda: predict(args)}[args.mode]()
