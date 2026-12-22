"""
What should act as the activation function when a neuron computes an integer count?

Any function of a count is a bank of thresholds, each adding or removing a level:
  f(s) = sum_j sign_j [s >= T + offset_j]
and a flip matters exactly where it crosses one of them. So a single rule covers a
1-bit step, multi-bit ramps and functions that go up and down again. Weights stay 1 bit.

  --act         step, ramp2 / ramp3 (2 and 3 bits), relu2, band (fires in the middle),
                tent (2-bit band), zigzag
  --thresholds  fixed      half of the inputs, as in exact_flips_jax.py
                calibrate  every neuron's average count on the first batch, then fixed
                follow     the running average count (an integer batch norm)
                learned    calibrate, then move by +-1 where that should help most
                free       the same, but every threshold of a neuron moves on its own,
                           so each neuron learns its own activation function
                bits       32 extra weights on inputs that are always 1, flipped like all others
  --skip        add the previous layer's count (between layers of the same width)

  python activations_jax.py --check
  python activations_jax.py --act ramp2 --thresholds learned --sizes 784 512 512 10
"""
import argparse
import time
from functools import partial

import jax
import jax.numpy as jnp

import exact_flips_jax as base

# (offsets in units of sqrt(inputs) / 2, signs). The output is divided by its largest value
BANKS = {'step': ([0.], [1]),
         'ramp2': ([-.7, 0., .7], [1, 1, 1]),
         'ramp3': ([-1.2, -.8, -.4, 0., .4, .8, 1.2], [1] * 7),
         'relu2': ([0., .6, 1.2], [1, 1, 1]),
         'band': ([-.7, .7], [1, -1]),
         'band4': ([-.4, .4], [1, -1]),
         'band10': ([-1., 1.], [1, -1]),
         'band14': ([-1.4, 1.4], [1, -1]),
         'tent': ([-1.2, -.5, .5, 1.2], [1, 1, -1, -1]),
         'zigzag': ([-1., 0., 1.], [1, -1, 1])}
EXTRA = 32


def levels(signs):
    return max(sum(signs[:i + 1]) for i in range(len(signs)))


@partial(jax.custom_vjp, nondiff_argnums=(0,))
def activate(signs, s, T, width):
    """s: counts (images, neurons), T: thresholds (len(signs), neurons)"""
    return sum(e * (s >= t) for e, t in zip(signs, T)) / levels(signs)


def activate_fwd(signs, s, T, width):
    return activate(signs, s, T, width), (s, T, width)


def activate_bwd(signs, saved, g):
    """Every threshold passes the signal on through its own window"""
    s, T, width = saved
    parts = jnp.stack([g * e * jax.scipy.stats.norm.pdf(s - t + .5, scale=width) / levels(signs)
                       for e, t in zip(signs, T)])
    return parts.sum(0), -parts.sum(1), jnp.zeros_like(width)


activate.defvjp(activate_fwd, activate_bwd)


def forward(weights, T, X, signs, window, extra, skip):
    """Returns logits, and the counts and outputs of the hidden layers"""
    counts, outputs, a, last = [], [], X, None
    for l, W in enumerate(weights):
        if extra:
            a = jnp.concatenate([a, jnp.ones((len(a), extra))], 1)
        s = a @ (1 - 2 * W).T + W.sum(1)
        if l == len(weights) - 1:
            return s * W.shape[1] ** -0.5, (counts, outputs)
        if skip and last is not None and last.shape == s.shape:
            s = s + last
        last = s
        counts.append(s)
        a = activate(signs, s, T[l], jnp.asarray(window * spread(W)))
        outputs.append(a)


def spread(W):
    """Typical variation of the count of W.shape[1] random bits"""
    return W.shape[1] ** .5 / 2


def around(center, W, offsets):
    return jnp.stack([center + jnp.round(c * spread(W)) for c in offsets])


def fixed(weights, offsets, skip):
    T, last = [], None
    for l, W in enumerate(weights[:-1]):
        t = W.shape[1] // 2
        if skip and l and weights[l - 1].shape[0] == W.shape[0]:
            t += last
        last = t
        T.append(around(jnp.full(W.shape[0], t, float), W, offsets))
    return T


def calibrate(weights, X, offsets, signs, window, extra, skip):
    """Centre every neuron on its average count, one layer after the other"""
    T = fixed(weights, offsets, skip)
    for l in range(len(T)):
        s = forward(weights, T, X, signs, window, extra, skip)[1][0][l]
        T[l] = around(jnp.round(s.mean(0)), weights[l], offsets)
    return T


def train(args):
    (X, Y), val, test = base.load_mnist(args.data)
    key, k = jax.random.split(jax.random.key(args.seed))
    extra = EXTRA if args.thresholds == 'bits' else 0
    sizes = args.sizes
    weights = [W for W in base.init(k, sizes)]
    if extra:
        key, k = jax.random.split(key)
        weights = [jnp.concatenate([W, jax.random.bernoulli(j, .5, (len(W), extra)).astype(float)], 1)
                   for W, j in zip(weights, jax.random.split(k, len(weights)))]
    offsets, signs = map(tuple, BANKS[args.act])
    run = partial(forward, signs=signs, window=args.window, extra=extra, skip=args.skip)
    T = (fixed(weights, offsets, args.skip) if args.thresholds in ('fixed', 'bits') else
         calibrate(weights, X[:1000], offsets, signs, args.window, extra, args.skip))
    zeros = partial(jax.tree.map, jnp.zeros_like)
    state = weights, zeros(weights), zeros(weights), T, zeros(T)

    def loss(weights, T, x, y):
        logits, (counts, _) = run(weights, T, x)
        return base.cross_entropy(logits, y).mean(), counts

    def step(state, batch):
        weights, M, V, T, MT = state
        index, rate = batch
        (GW, GT), counts = jax.grad(loss, (0, 1), has_aux=True)(weights, T, X[index], Y[index])
        P = [g * (1 - 2 * W) for g, W in zip(GW, weights)]
        new = [base.flip_top(W, m, v, p, args.momentum, args.ratio * rate, args.ratio, args.sure)
               for W, m, v, p in zip(weights, M, V, P)]
        weights, M, V = map(list, zip(*new))
        if args.thresholds == 'follow':
            T = [.99 * t + .01 * around(s.mean(0), W, offsets) for t, s, W in zip(T, counts, weights)]
        if args.thresholds in ('learned', 'free'):
            if args.thresholds == 'learned':  # one signal for all thresholds of a neuron
                GT = [g.sum(0, keepdims=True) * jnp.ones_like(g) for g in GT]
            MT = [args.momentum * m + g for m, g in zip(MT, GT)]
            moves = []
            for m in MT:  # those with the strongest signal move by one count
                k = max(1, round(args.move * m.size))
                bar = jax.lax.top_k(jnp.abs(m).ravel(), k)[0]
                bar = bar[jnp.clip(jnp.ceil(k * rate).astype(int) - 1, 0, k - 1)]
                moves.append((jnp.abs(m) >= bar) & (m != 0))
            T = [t - jnp.sign(m) * go for t, m, go in zip(T, MT, moves)]
            MT = [jnp.where(go, 0, m) for m, go in zip(MT, moves)]
        return (weights, M, V, T, MT), None

    epoch_step = jax.jit(lambda state, batches: jax.lax.scan(step, state, batches)[0])

    @jax.jit
    def accuracy(state, x, y):
        return 100 * (run(state[0], state[3], x)[0].argmax(1) == y).mean()

    @jax.jit
    def stuck_share(state, x):
        """Per hidden layer: neurons giving their usual output for over 99% of images"""
        return [((jnp.abs(a - jnp.median(a, 0)) > 1e-6).mean(0) < .01).mean() for a in run(state[0], state[3], x)[1][1]]

    n = len(X) // args.batch
    history, stuck, start = [], [], time.perf_counter()
    for epoch in range(args.epochs):
        key, k = jax.random.split(key)
        index = jax.random.permutation(k, len(X))[:n * args.batch].reshape(n, -1)
        left = 1 - (epoch * n + jnp.arange(n)) / (args.epochs * n)
        state = epoch_step(state, (index, left ** args.power))
        history.append(float(accuracy(state, *val)))
        stuck.append([100 * float(v) for v in stuck_share(state, val[0][:5000])])
    print(f'{args.act:7} {args.thresholds:9} w={args.window:g} skip={args.skip:d} {args.sizes[1:-1]} seed {args.seed} epochs={args.epochs} power={args.power:g} ratio={args.ratio:g} sure={args.sure:g} | '
          f'val ' + ' '.join(f'{h:.1f}' for h in history) + f' | train {accuracy(state, X[:10000], Y[:10000]):.1f} | '
          'stuck % ' + ' '.join('/'.join(f'{v:.0f}' for v in epoch) for epoch in stuck)
          + (f' | test {accuracy(state, *test):.2f}' if args.test else '') + f' | {time.perf_counter() - start:.0f} s', flush=True)


def check():
    """With one fixed threshold this must equal exact_flips_jax.window_signal"""
    jax.config.update('jax_enable_x64', True)
    a, b, c = jax.random.split(jax.random.key(0), 3)
    weights = base.init(a, [40, 30, 30, 10])
    X, Y = jax.random.bernoulli(b, .5, (64, 40)).astype(float), jax.random.randint(c, (64,), 0, 10)
    G = jax.grad(lambda w: base.cross_entropy(forward(w, fixed(w, (0.,), False), X, (1,), 1., 0, False)[0], Y).mean())(weights)
    want = base.window_signal(weights, X, Y, 1., spread=1.)[0]
    print('largest difference from window_signal:', max(float(jnp.abs(g * (1 - 2 * W) - p).max()) for g, W, p in zip(G, weights, want)))
    # The slope of every bank must equal the slope of its smoothed version
    s, cdf = jnp.arange(-60., 60)[:, None], jax.scipy.stats.norm.cdf
    for name, (offsets, signs) in BANKS.items():
        T = jnp.round(10. * jnp.asarray(offsets))[:, None]
        smooth = lambda s, T: sum(e * cdf(s - t + .5, scale=10.) for t, e in zip(T, signs)).sum() / levels(signs)
        got = jax.grad(lambda s, T: activate(signs, s, T, jnp.asarray(10.)).sum(), (0, 1))(s, T)
        want = jax.grad(smooth, (0, 1))(s, T)
        assert max(jnp.abs(g - w).max() for g, w in zip(got, want)) < 1e-12, name
    print('slopes of all activations match their smoothed versions')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check', action='store_true')
    p.add_argument('--act', default='step', choices=list(BANKS))
    p.add_argument('--thresholds', default='fixed', choices=['fixed', 'calibrate', 'follow', 'learned', 'free', 'bits'])
    p.add_argument('--skip', action='store_true')
    p.add_argument('--sizes', type=int, nargs='+', default=[784, 512, 512, 10])
    p.add_argument('--window', type=float, default=1., help='window width in units of the spread')
    p.add_argument('--ratio', type=float, default=.0003)
    p.add_argument('--sure', type=float, default=0., help='see exact_flips_jax.flip_top')
    p.add_argument('--move', type=float, default=.05, help='fraction of thresholds to move per step')
    p.add_argument('--momentum', type=float, default=.99)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--power', type=float, default=1., help='flip rate shrinks like (time left)^power')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--test', action='store_true', help='also report test accuracy')
    p.add_argument('--data', default='../data')
    args = p.parse_args()
    check() if args.check else train(args)
