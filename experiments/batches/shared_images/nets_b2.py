"""PART B, the opponents: two shared layers with the same inputs as the tables (3x3 pixels -> 2 numbers; the nine 'cross' taps -> 2 numbers), each through
`hidden` tanh units; every output summed over places; one linear layer per task on the four sums. 'binary': outputs are signs (0/1), trained through
the derivative of tanh; `noise`: normal noise added to each output before the tanh, falling to 0 at half of the steps. Adam on all tasks at once. A binary network becomes two tables and is read exactly like g1, g2."""
import numpy as np, jax, jax.numpy as jnp
from functools import partial
from library import taps
BITS = 2. * ((np.arange(512)[:, None] >> np.arange(9)) & 1) - 1; T = taps('cross')


def init(rng, k, h):
    a = lambda m, n: jnp.asarray(rng.normal(size=(m, n)) / np.sqrt(m), jnp.float32)
    return [[a(9, h), jnp.zeros(h), a(h, k), jnp.zeros(k)] for _ in range(2)]


def unit(p, x, binary, noise=0., key=None):
    s = jnp.tanh(x @ p[0] + p[1]) @ p[2] + p[3]; s = s if key is None else s + noise * jax.random.normal(key, s.shape); t = jnp.tanh(s)
    return t + jax.lax.stop_gradient(jnp.where(s > 0, 1., -1.) - t) if binary else t


def sums(p, X, binary, noise=0., key=None):
    """X (..., 144) codes -> (..., 4) sums over places of the outputs, in units of ten places"""
    a, b = (None, None) if key is None else jax.random.split(key)
    m = unit(p[0], jnp.asarray(BITS, jnp.float32), binary, noise, a)[X].reshape(*X.shape[:-1], 12, 12, -1)
    v = unit(p[1], jnp.stack([m[..., r:r + 10, c:c + 10, o] for o, r, c in T], -1), binary, noise, b)
    return jnp.concatenate([m.sum((-3, -2)), v.sum((-3, -2))], -1) / 20


@partial(jax.jit, static_argnames=('binary',))
def step(q, M, V, X, y, t, lr, decay, binary, noise, key):
    def total(q):
        p, w, b = q; return jnp.logaddexp(0, -y * (jnp.einsum('tnk,tk->tn', sums(p, X, binary, noise, key), w) + b[:, None])).mean(1).sum() + decay * (w ** 2).sum()
    G = jax.grad(total)(q); M = jax.tree.map(lambda m, g: .9 * m + .1 * g, M, G); V = jax.tree.map(lambda v, g: .999 * v + .001 * g * g, V, G)
    return jax.tree.map(lambda a, m, v: a - lr * (m / (1 - .9 ** t)) / (jnp.sqrt(v / (1 - .999 ** t)) + 1e-8), q, M, V), M, V


def learn_net(sets, rng, binary, k=2, hidden=16, lr=.01, decay=.001, steps=500, batch=32, noise=0.):
    X, y = np.stack([s[0] for s in sets]).astype(np.int32), np.stack([s[1] for s in sets]).astype(np.float32); n, N = y.shape
    q = (init(rng, k, hidden), jnp.zeros((n, 2 * k)), jnp.zeros(n)); M = jax.tree.map(jnp.zeros_like, q); V = M
    key = jax.random.PRNGKey(int(rng.integers(1 << 30)))
    for t in range(1, steps + 1):
        i = rng.integers(0, N, (n, batch)); q, M, V = step(q, M, V, np.take_along_axis(X, i[:, :, None], 1), np.take_along_axis(y, i, 1), t, lr * min(1, 2 * (1 - t / (steps + 1))), decay, binary, noise * max(0., 1 - 2 * t / steps), jax.random.fold_in(key, t) if noise else None)
    if not binary: return ('net', q[0])
    return [(l, (np.asarray(unit(p, jnp.asarray(BITS, jnp.float32), True)).T > 0).astype(np.int64)) for l, p in zip((-1, (0, 'cross')), q[0])]


def net_sums(p, X): return np.concatenate([np.asarray(sums(p, jnp.asarray(X[i:i + 500].astype(np.int32)), False)) for i in range(0, len(X), 500)]).astype(float)
