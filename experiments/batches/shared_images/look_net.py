"""Threshold a trained real network into two tables (seed 7, matched world). python look_net.py STATE.pkl ..."""
import pickle, sys
import scored_b as B
from compose import *; from nets_b2 import *; from nets import ridge_logistic
W = B.world(7, 'matched', 40); tr = true_layers(); X = W['test'][0][0]; w1 = np.bincount(np.concatenate([a.ravel() for a, _ in W['learn']]), minlength=512).astype(float); H = jnp.asarray(BITS, jnp.float32)
def ridge(f, s): (a, y), (c, z) = s; M, N = f(a), f(c); d = M.std(0) + 1e-6; w, b = ridge_logistic(M / d, y, .001); return 100 * np.mean((N / d @ w + b > 0) != (z > 0))
def rep(name, f): print(f'  {name:44s} held-out {np.mean([ridge(f, s) for s in W["spare"]]):.1f} | new at 100 {np.mean([ridge(f, s) for s in zip(W["train"][100], W["test"])]):.1f} | LL {ridge(f, W["LL"]):.1f}')
rep('known answer', lambda X: on(tr, X))
bits = lambda e: '/'.join(''.join('.#'[e >> (3 * r + c) & 1] for c in range(3)) for r in range(3))
for f in sys.argv[1:]:
    p = pickle.load(open(f, 'rb'))[1][0]; v1 = np.asarray(unit(p[0], H, False)).T; print(f)
    rep('real network', lambda X: net_sums(p, X))
    # graded values of g1 on the windows that occur
    u = w1 / w1.sum()
    for o in range(2):
        e = np.argsort(-w1)[:24]; print(f'  g1 unit {o}: share of places with |value| > .9: {100 * u[np.abs(v1[o]) > .9].sum():.0f}%; levels', np.round(np.quantile(np.repeat(v1[o], w1.astype(int)), (.01, .1, .5, .9, .95, .99)), 2))
        for g, name in ((tr[0][1][0], 'row of 3'), (tr[0][1][1], 'column of 3')):
            m = [((v1[o] > 0) == g), ((v1[o] > 0) != g)]; q = u.copy(); q[0] = 0; q /= q.sum(); print(f'     sign against {name}: agrees on {100 * max(q @ a for a in m):.0f}% of non-empty places')
        rare = [i for i in e if (v1[o][i] > 0) != (v1[o][0] > 0)]; print('     windows whose sign differs from the empty window:', [bits(i) for i in rare][:10], len(rare), 'of the 24 commonest')
    g1 = (v1 > 0).astype(int); g2 = (np.asarray(unit(p[1], H, False)).T > 0).astype(int)
    rep('both layers cut at 0', lambda X: on([(-1, g1), ((0, 'cross'), g2)], X))
    def halfway(X):     # g1 real, g2 cut at 0: which layer does not survive
        m = jnp.asarray(v1.T, jnp.float32)[X.astype(int)].reshape(len(X), 12, 12, -1); return np.asarray(unit(p[1], jnp.stack([m[:, r:r + 10, c:c + 10, o] for o, r, c in T], -1), False))
    rep('g1 real, g2 cut at 0', lambda X: np.concatenate([v1[:, X].sum(2).T, (halfway(X) > 0).sum((1, 2))], 1).astype(float))
    V = halfway(X); C2 = codes_of(tr, X)[1]; t = tr[1][1][0][C2].reshape(V.shape[:3]).astype(float)
    print('  g2 real, unit by unit: correlation of its sum with #LL-part count', [round(float(np.corrcoef(V[..., o].sum((1, 2)), t.sum((1, 2)))[0, 1]), 2) for o in range(2)], '| place by place', [round(float(np.corrcoef(V[..., o].ravel(), t.ravel())[0, 1]), 2) for o in range(2)])
