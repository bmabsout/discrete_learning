"""
The opponents: a relaxed network whose first part is shared by the tasks. The first part reads the same 3x3 window (9 bits as
-1/+1) and gives k numbers through `hidden` units (0: straight from the 9 bits); 'real': tanh; 'binary': the sign, trained through
the derivative of tanh. Each task has its own linear layer on the k x 144 outputs. Adam. On a new task the first part is fixed.
Both first parts are functions of the 9 bits, so they are kept as a table (k, 512); a binary one can be read by the same votes as g.
"""
import numpy as np
import jax, jax.numpy as jnp
from functools import partial

BITS = 2. * ((np.arange(512)[:, None] >> np.arange(9)) & 1) - 1


def init(rng, k, hidden):
    a = lambda m, n: jnp.asarray(rng.normal(size=(m, n)) / np.sqrt(m), jnp.float32)
    return [(a(9, hidden), jnp.zeros(hidden))] * bool(hidden) + [(a(hidden or 9, k), jnp.zeros(k))]


def table(p, binary):
    h = jnp.asarray(BITS, jnp.float32)
    for W, b in p[:-1]:
        h = jnp.tanh(h @ W + b)
    s = h @ p[-1][0] + p[-1][1]; t = jnp.tanh(s)
    return t + jax.lax.stop_gradient(jnp.where(s > 0, 1., -1.) - t) if binary else t


def total(q, X, y, binary, decay):
    p, w, b = q
    m = y * (jnp.einsum('tnpk,tpk->tn', table(p, binary)[X], w) + b[:, None])
    return jnp.logaddexp(0, -m).mean(1).sum() + decay * (w ** 2).sum()


@partial(jax.jit, static_argnames=('binary',))
def step(q, M, V, X, y, t, lr, decay, binary):
    G = jax.grad(total)(q, X, y, binary, decay)
    M = jax.tree.map(lambda m, g: .9 * m + .1 * g, M, G); V = jax.tree.map(lambda v, g: .999 * v + .001 * g * g, V, G)
    q = jax.tree.map(lambda a, m, v: a - lr * (m / (1 - .9 ** t)) / (jnp.sqrt(v / (1 - .999 ** t)) + 1e-8), q, M, V)
    return q, M, V


def learn_net(sets, k, rng, binary, hidden=0, lr=.01, decay=.003, steps=400, batch=100):
    """-> table (k, 512): real, or 0/1 if binary"""
    X, y = np.stack([s[0] for s in sets]), np.stack([s[1] for s in sets]).astype(np.float32)
    T, N = y.shape
    q = (init(rng, k, hidden), jnp.zeros((T, 144, k)), jnp.zeros(T))
    M = jax.tree.map(jnp.zeros_like, q); V = M
    for t in range(1, steps + 1):
        i = rng.integers(0, N, (T, min(batch, N)))
        q, M, V = step(q, M, V, np.take_along_axis(X, i[:, :, None], 1).astype(np.int32), np.take_along_axis(y, i, 1), t, lr, decay, binary)
    A = np.asarray(table(q[0], binary)).T
    return (A > 0).astype(np.int64) if binary else A.astype(np.float64)


def ridge_logistic(A, y, decay, steps=12):
    """Newton in the dual size (few examples): min mean log loss + decay |w|^2, bias free. -> w, b"""
    N = len(y); K = A @ A.T; a = np.zeros(N); b = 0.
    for _ in range(steps):
        f = K @ a + b; p = 1 / (1 + np.exp(np.clip(y * f, -30, 30)))
        w = np.maximum(p * (1 - p), 1e-6) / N; r = f + (y * p / N) / w      # weighted least squares on target r
        S = np.zeros((N + 1, N + 1)); S[:N, :N] = K + np.diag(2 * decay / w); S[:N, N] = 1; S[N, :N] = 1
        z = np.linalg.solve(S, np.r_[r, 0]); a, b = z[:N], z[N]
    return A.T @ a, b


def net_error(A, trains, tests, decay):
    """The linear layer learned anew for each task with the first part fixed -> its errors"""
    out = []
    for (X, y), (X2, y2) in zip(trains, tests):
        f = lambda X: A.T[X].reshape(len(X), -1)
        w, b = ridge_logistic(f(X), y, decay)
        m = y2 * (f(X2) @ w + b); out.append(float(np.mean((m < 0) + .5 * (m == 0))))
    return out
