"""PART B, the networks trained long: the same network and Adam step as nets_b2.py, constant learning rate, one run, results at every step count in `at`.
python nets_long.py KIND HIDDEN LR START AT,AT,...   : seed 7, matched world -> runs/N/long.txt ; state kept in runs/N/long_*.pkl to go on from"""
import os, pickle, sys, time
from nets_b2 import *


def learn_long(sets, rng, binary, at, k=2, hidden=16, lr=.01, decay=.001, batch=32, state=None):
    """yields (steps, layers, state)"""
    X, y = np.stack([s[0] for s in sets]).astype(np.int32), np.stack([s[1] for s in sets]).astype(np.float32); n, N = y.shape
    if state is None: q = (init(rng, k, hidden), jnp.zeros((n, 2 * k)), jnp.zeros(n)); M = jax.tree.map(jnp.zeros_like, q); state = (0, q, M, M)
    t0, q, M, V = state
    for t in range(t0 + 1, max(at) + 1):
        i = rng.integers(0, N, (n, batch)); q, M, V = step(q, M, V, np.take_along_axis(X, i[:, :, None], 1), np.take_along_axis(y, i, 1), t, lr, decay, binary, 0., None)
        if t in at:
            A = [(l, (np.asarray(unit(p, jnp.asarray(BITS, jnp.float32), True)).T > 0).astype(np.int64)) for l, p in zip((-1, (0, 'cross')), q[0])] if binary else ('net', q[0])
            yield t, A, (t, *jax.tree.map(np.asarray, (q, M, V)), )


if __name__ == '__main__':
    import scored_b as B; from compose import on; from nets import ridge_logistic
    kind, h, lr, start = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); at = tuple(map(int, sys.argv[5].split(','))); t0 = time.time(); W = B.world(7, 'matched', 40)
    name = f'runs/N/long_{kind}_{h}_{lr}_{start}.pkl'; state = pickle.load(open(name, 'rb')) if os.path.exists(name) else None
    for t, A, s in learn_long(W['learn'], np.random.default_rng([7, h, start, kind == 'binary', 9, state[0] if state else 0]), kind == 'binary', at, hidden=h, lr=lr, state=state):
        f = (lambda X: net_sums(A[1], X)) if kind == 'real' else (lambda X: on(A, X))
        def e(tr, te): M, M2 = f(tr[0]), f(te[0]); d = M.std(0) + 1e-6; w, b = ridge_logistic(M / d, tr[1], .001); return 100 * np.mean((M2 / d @ w + b > 0) != (te[1] > 0))
        line = f"{kind} {h} {lr} {start} steps {t} | held-out {np.mean([e(*a) for a in W['spare']]):.1f} | LL {e(*W['LL']):.1f} | {time.time() - t0:.0f}s"; print(line, flush=True); open('runs/N/long.txt', 'a').write(line + '\n'); pickle.dump(s, open(name, 'wb'))
