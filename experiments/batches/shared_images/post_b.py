"""PART B, after the scored run (exploratory): is the corner still in reach on the g1 that was learned? For each seed, on the chosen learned g1 (40 tasks) and on its random one:
g2 learned while each F_t is fitted to the counts of the KNOWN corner function in the same images ('votes given'), 2 starts. Also what the learned g1 is."""
import pickle, sys, numpy as np
import scored_b as B
from compose import *
def learn_given(S, layers, rng, k=2, rounds=40, few=60, most=64):
    tr = true_layers(); src = (0, 'cross'); C = [codes_of(layers + [(src, np.zeros((k, 512), int))], X)[-1].astype(np.int64) for X, _ in S]; old = [on(layers, X) for X, _ in S]; known = [on(tr, X)[:, 2] for X, _ in S]
    g = (rng.random((k, 512)) < .1).astype(np.int64); held = np.zeros(g.shape); E = np.empty((len(S), k, 512))
    for t in range(rounds):
        J = []
        for (X, y), O, c, n in zip(S, old, C, known):
            p = rng.permutation(len(y)); a, b = p[:few], p[few:]; w, b0, beta = fit_scaled(np.c_[O[a], n[a]], y[a].astype(float))
            J.append((c[b], y[b].astype(np.int64), np.array([w[-1]] + [0] * (k - 1), np.int64), (O[b] @ w[:-1] - b0 - 1).astype(np.int64), losses(beta)))
        for n in range(most):
            for j, (c, y, w, off, table) in enumerate(J): effects(g, c, y, w, off, table, MIDDLE, E[j])
            s = E.sum(0); h = (E < -1e-9).sum(0) - (E > 1e-9).sum(0) - s / (1 + np.abs(s)); i = int(np.argmax(h))
            if h.flat[i] < 1: break
            g.flat[i] ^= 1
        if t >= rounds // 2: held += 2 * g - 1
    return src, np.where(held == 0, g, held > 0).astype(np.int64)
bits = lambda e: '/'.join(''.join('.#'[e >> (3 * r + c) & 1] for c in range(3)) for r in range(3))
for seed in map(int, sys.argv[1:]):
    W = B.world(seed, 'matched', 40)
    for arm in ('learned', 'random'):
        d = min((pickle.load(open(f'runs/B/{seed}_matched_{arm}_40_{i}.pkl', 'rb')) for i in range(4)), key=lambda d: d['spare'][:, 0].mean()); g1 = d['A'][0]; r = []
        for s in range(2 if seed else 0): A = [g1, learn_given(W['learn'], [g1], np.random.default_rng([seed, 99, s]))]; r.append(100 * errors(A, [W['LL'][0]], [W['LL'][1]]).mean())
        print(seed, arm, 'g1: LL error as scored %.1f' % (100 * d['LL'][0]), '| with the votes of the known corner', np.round(r, 1), flush=True)
        if arm == 'learned':
            w = np.bincount(W['learn'][0][0].ravel(), minlength=512); common = np.argsort(-w)[:40]
            for o in range(2): t = g1[1][o]; print('    output', o, 'for the empty window:', t[0], '| windows (of the 40 commonest) that differ from it:', ' '.join(bits(e) for e in common if t[e] != t[0]))
