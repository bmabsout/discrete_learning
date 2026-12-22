"""
What does learning by flipping the bits of floating point weights do?

  python float_bit_descent.py step      one weight on a parabola: which step does it take?
  python float_bit_descent.py stuck     repeat until no flip helps: where does it end?
  python float_bit_descent.py network   train a small network with float16 weights
"""
import sys
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from float_gates import flips, raw


def bit_moves(x):
    """Changes of the value of x available by flipping one bit"""
    with np.errstate(all='ignore'):
        d = flips(x).astype(float) - x.astype(float)[..., None]
    return np.where(np.isfinite(d), d, np.nan)


def carry_moves(x):
    """Changes available by adding or subtracting a power of two (down to 1 ulp)"""
    M = np.finfo(x.dtype).nmant
    top = 2. ** np.ceil(np.log2(np.maximum(abs(x.astype(float)), np.finfo(x.dtype).tiny)))
    steps = top[..., None] * 2. ** np.arange(-M, 3)
    with np.errstate(all='ignore'):
        moved = (x.astype(float)[..., None] + np.concatenate([steps, -steps], -1)).astype(x.dtype)
        d = moved.astype(float) - x.astype(float)[..., None]
    return np.where(np.isfinite(d), d, np.nan)


MOVES = {'flip one bit': bit_moves, 'add a power of two': carry_moves}


def start(rng, dtype, n):
    draw = lambda: (rng.choice([-1, 1], n) * 2 ** rng.uniform(-3, 3, n)).astype(dtype)
    return draw(), draw()


def step(rng, n=20000):
    """Loss (x - a)^2: compare the best single flip with the exact Newton step a - x"""
    print('Best single move on (x - a)^2, compared with the step a - x that solves it at once')
    out = {}
    for dtype in (np.float16, np.float32):
        x, a = start(rng, dtype, n)
        newton = a.astype(float) - x
        for name, moves in MOVES.items():
            d = moves(x)
            best = np.nanargmin((d - newton[:, None]) ** 2, 1)
            ratio = (d[np.arange(n), best] / np.where(newton == 0, np.nan, newton))
            ratio = ratio[np.isfinite(ratio)]
            out[np.dtype(dtype).name, name] = ratio
            q = np.percentile(ratio, [5, 25, 50, 75, 95])
            print(f'  {np.dtype(dtype)} {name:20} step / Newton step: ' + ' '.join(f'{v:5.2f}' for v in q)
                  + f'  (5 25 50 75 95%)  within a factor of 2: {100 * np.mean((ratio > .5) & (ratio < 2)):.0f}%')
    return out


def stuck(rng, n=5000, limit=200):
    print('\nRepeating the best move until none helps, relative distance |x - a| / |a| at the end')
    out = {}
    for dtype in (np.float16, np.float32):
        for name, moves in MOVES.items():
            x, a = start(rng, dtype, n)
            steps = np.zeros(n, int)
            for _ in range(limit):
                d = moves(x)
                gap = a.astype(float) - x
                best = d[np.arange(n), np.nanargmin((d - gap[:, None]) ** 2, 1)]
                better = abs(gap - best) < abs(gap)
                if not better.any():
                    break
                x = np.where(better, x.astype(float) + best, x).astype(dtype)
                steps += better
            error = abs(x.astype(float) - a) / abs(a.astype(float))
            out[np.dtype(dtype).name, name] = error
            print(f'  {np.dtype(dtype)} {name:20} exact hit {100 * np.mean(error == 0):3.0f}% | '
                  f'off by more than 1%: {100 * np.mean(error > .01):3.0f}% | '
                  f'worst {error.max():.0e} | average {steps.mean():.1f} moves')
    return out


# ------------------------------------------------- a small network

SIZES = (1, 16, 16, 1)
DAMPING = (0.01, 0.1, 1., 10.)


def unpack(p):
    out, i = [], 0
    for a, b in zip(SIZES, SIZES[1:]):
        out.append((p[i:i + a * b].reshape(a, b), p[i + a * b:i + a * b + b]))
        i += a * b + b
    return out


def predict(p, X):
    for l, (W, b) in enumerate(unpack(p)):
        X = X @ W + b
        if l < len(SIZES) - 2:
            X = jnp.tanh(X)
    return X[:, 0]


XS = jnp.linspace(-1, 1, 128)[:, None]
YS = jnp.sin(3 * jnp.pi * XS[:, 0]) * jnp.exp(-XS[:, 0])


@jax.jit
def loss(p):
    return jnp.mean((predict(p, XS) - YS) ** 2)


losses = jax.jit(jax.vmap(loss))


@jax.jit
def after_moves(p, d):
    """Exact loss after each single move, d has shape (weights, moves)"""
    return jax.lax.map(lambda i: loss(p.at[i // d.shape[1]].add(d.ravel()[i])),
                       jnp.arange(d.size), batch_size=512).reshape(d.shape)


@jax.jit
def derivatives(p):
    """Gradient and the diagonal of the Gauss-Newton curvature"""
    J = jax.jacrev(partial(predict, X=XS))(p)
    return 2 * J.T @ (predict(p, XS) - YS) / len(XS), 2 * jnp.mean(J ** 2, 0)


def train_moves(p, moves, signal, steps):
    """
    Each weight proposes its best move, then the best 1, 2, 4, ... or all are made,
    whichever lowers the loss most. Signals for the change caused by a move d:
      exact      try it
      gradient   g d, which always favours the largest move
      curvature  g d + (h + damping) d^2 / 2, trying several dampings
    """
    history, counts = [float(loss(p))], []
    sizes = [2 ** k for k in range(int(np.log2(len(p))) + 1)]
    for _ in range(steps):
        d = moves(p)
        d = np.where(np.isfinite(d) & (abs(p[:, None] + d) < 100), d, 0)
        if signal == 'exact':
            changes = [np.asarray(after_moves(jnp.asarray(p, jnp.float32), jnp.asarray(d, jnp.float32))) - history[-1]]
        else:
            g, h = map(np.asarray, derivatives(jnp.asarray(p, jnp.float32)))
            changes = [g[:, None] * d + (h[:, None] + damping) * d ** 2 / 2 for damping in DAMPING] \
                if signal == 'curvature' else [g[:, None] * d]
        trial, used = [], []
        for change in changes:
            best = np.argmin(change, 1)
            gain, step = change[np.arange(len(p)), best], d[np.arange(len(p)), best]
            order = np.argsort(gain)
            for k in sizes:
                use = order[:k][gain[order[:k]] < 0]
                row = p.copy()
                row[use] = (p[use] + step[use]).astype(p.dtype)
                trial.append(row)
                used.append(len(use))
        value = np.asarray(losses(jnp.asarray(np.stack(trial), jnp.float32)))
        k = np.nanargmin(value)
        if not value[k] < history[-1]:
            break
        p = trial[k]
        history.append(float(value[k]))
        counts.append(used[k])
    return history, counts


def train_smooth(p, steps, rate, adam):
    p = jnp.asarray(p, jnp.float32)

    @jax.jit
    def run(p):
        def body(s, t):
            p, m, v = s
            value, g = jax.value_and_grad(loss)(p)
            if adam:
                m, v = .9 * m + .1 * g, .999 * v + .001 * g ** 2
                g = m / (1 - .9 ** (t + 1)) / (jnp.sqrt(v / (1 - .999 ** (t + 1))) + 1e-8)
            return (p - rate * g, m, v), value
        return jax.lax.scan(body, (p, jnp.zeros_like(p), jnp.zeros_like(p)), jnp.arange(steps + 1.))[1]
    return [float(v) for v in run(p)]


def network(steps=300, seeds=3):
    print(f'\nFitting a curve with a {"-".join(map(str, SIZES))} tanh network, float16 weights, '
          f'median loss over {seeds} seeds')
    curves = {}
    for seed in range(seeds):
        p = np.random.default_rng(seed).normal(0, .5, sum((a + 1) * b for a, b in zip(SIZES, SIZES[1:]))).astype(np.float16)
        for name, moves, signal in (('flip a bit, exact effect', bit_moves, 'exact'),
                                    ('flip a bit, gradient x step', bit_moves, 'gradient'),
                                    ('flip a bit, gradient + curvature', bit_moves, 'curvature'),
                                    ('add 2^k, exact effect', carry_moves, 'exact'),
                                    ('add 2^k, gradient + curvature', carry_moves, 'curvature')):
            curves.setdefault(name, []).append(train_moves(p, moves, signal, steps))
        for name, adam, rates in (('gradient descent, best rate', False, (.01, .03, .1, .3)),
                                  ('Adam, best rate', True, (.003, .01, .03, .1))):
            runs = [train_smooth(p, steps, r, adam) for r in rates]
            curves.setdefault(name, []).append((min(runs, key=lambda c: np.nan_to_num(c[-1], nan=np.inf)), [len(p)]))
    marks = [m for m in (10, 30, 100, 300) if m <= steps]
    print(' ' * 36 + ''.join(f'step {m:<7}' for m in marks) + 'steps until stuck | weights changed per step')
    for name, runs in curves.items():
        at = [np.median([c[min(m, len(c) - 1)] for c, _ in runs]) for m in marks]
        ends = [len(c) - 1 for c, _ in runs]
        print(f'  {name:34}' + ''.join(f'{v:<12.1e}' for v in at)
              + f'{str(ends) if min(ends) < steps else "-":17} | {np.median(np.concatenate([n for _, n in runs])):.0f}')
    return curves


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    chosen = sys.argv[1:] or ['step', 'stuck', 'network']
    for name in chosen:
        {'step': lambda: step(rng), 'stuck': lambda: stuck(rng), 'network': network}[name]()
