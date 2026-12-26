"""
PART B, scored program. python scored_b.py SEED WORLD ARM T START -> runs/B/SEED_WORLD_ARM_T_START.pkl : one start of one arm; the choice among starts is made in
judge_b.py by the error on spare images of the learning tasks. T learning tasks with 16000 images together (T=40: 100 a side; pools of 8000 images are shared by tasks).
Arms: known (g1 and g2 given), g1given (only the known g1), true (known g1, g2 learned), learned (both learned, one after the other), random (random g1, g2 learned),
kept (as true, but g2 starts at the known answer), 'votes given' (as true, but while g2 is learned the votes are those that fit the known g2),
one (one 3x3 table, 4 outputs), wide (one table over the 21 pixels, 2 outputs), binary, real (two shared layers, all at once)."""
import pickle, sys, time
from compose import *
WORLDS, ARMS, U, NS, NOISE = ('matched', 'free'), ('known', 'g1given', 'true', 'learned', 'random', 'one', 'wide', 'binary', 'real', 'kept', 'votes given'), 16, (10, 30, 100, 300), .005


def world(seed, kind, T):
    rng = np.random.default_rng([seed, WORLDS.index(kind)]); ts = tasks(kind, rng); pool = [images(8000, kind, NOISE, rng) for _ in range(4)]       # learning, spare, new, test
    def pick(t, n, part, i):
        r = np.random.default_rng([seed, WORLDS.index(kind), part, i, n]); C, K, _ = pool[part]; l = K @ t[0] >= t[1]
        j = np.concatenate([r.choice(np.flatnonzero(l == v), min(n, (l == v).sum()), replace=False) for v in (True, False)]); return C[j], np.where(l[j], 1, -1)
    new, old = list(enumerate(ts[:U])), list(enumerate(ts[U:U + T])); LL = lambda p: (pool[p][0][:1500], np.where(pool[p][1][:1500, 0] > 0, 1, -1))
    assert len(old) == T
    return dict(ts=ts, learn=[pick(t, 4000 // T, 0, 100 + i) for i, t in old], spare=[(pick(t, 60, 1, 100 + i), pick(t, 300, 1, 200 + i)) for i, t in old],
                train={n: [pick(t, n, 2, i) for i, t in new] for n in NS}, test=[pick(t, 400, 3, i) for i, t in new], LL=(LL(2), LL(3)), example=pool[3][0][:300], counts=pool[3][1][:300])


def main(seed, kind, arm, T, start):
    from nets import ridge_logistic
    t0 = time.time(); seed, T, start = int(seed), int(T), int(start); W = world(seed, kind, T); S = W['learn']; true = true_layers()
    rng = np.random.default_rng([seed, WORLDS.index(kind), ARMS.index(arm), T, start])
    if arm == 'known': A = true
    elif arm == 'g1given': A = true[:1]
    elif arm in ('true', 'learned', 'random'):
        g1 = {'true': lambda: true[0], 'learned': lambda: learn(S, [], -1, 2, rng), 'random': lambda: (-1, rng.integers(0, 2, (2, 512)))}[arm](); A = [g1, learn(S, [g1], (0, 'cross'), 2, rng, start=.1)]
    elif arm == 'kept': A = [true[0], learn(S, true[:1], (0, 'cross'), 2, rng, start=np.concatenate([true[1][1], (rng.random((1, 512)) < .1).astype(np.int64)]))]
    elif arm == 'votes given': A = [true[0], learn(S, true[:1], (0, 'cross'), 2, rng, start=.1, guide=true[1][1][0])]
    elif arm == 'one': A = [learn(S, [], -1, 4, rng, start=(.5, .1)[start % 2])]
    elif arm == 'wide': A = [learn(S, [], 'wide', 2, rng, start=(.5, .1)[start % 2])]
    else:
        from nets_b import learn_net, net_sums
        n = min(len(y) for _, y in S); r = np.random.default_rng(0); A = learn_net([(X[i], y[i]) for X, y in S for i in [r.permutation(len(y))[:n]]], rng, arm == 'binary', lr=(.03, .01)[start % 2], steps=1500)
    f = (lambda X: net_sums(A[1], X)) if arm == 'real' else (lambda X: on(A, X))
    def two(tr, te):        # -> error of the counting reader, of the linear reader (spread 1 per column)
        (X, y), (X2, y2) = tr, te; M, M2 = f(X), f(X2); s = M.std(0) + 1e-6; w, b = ridge_logistic(M / s, y, .001); e = [np.mean((M2 / s @ w + b > 0) != (y2 > 0))]
        if arm != 'real': w, b, _ = fit_scaled(M, y.astype(float)); e.insert(0, np.mean((M2 @ w > b) != (y2 > 0)))
        return e if arm != 'real' else e * 2
    out = dict(arg=(seed, kind, arm, T, start), A=A, spare=np.array([two(*s) for s in W['spare']]), test={n: np.array([two(a, b) for a, b in zip(W['train'][n], W['test'])]) for n in NS}, LL=np.array(two(*W['LL'])), tasks=W['ts'])
    if arm != 'real':       # how each output's count goes with the number of LL
        c = on(A, W['example']); out['with #LL'] = [float(np.corrcoef(v, W['counts'][:, 0])[0, 1]) if v.std() else 0. for v in c.T]
    print(*out['arg'], '| spare %.1f' % (100 * out['spare'][:, 0].mean()), '| new', *('%.1f' % (100 * out['test'][n][:, 0].mean()) for n in NS), '| LL %.1f' % (100 * out['LL'][0]), '| %.0fs' % (time.time() - t0), flush=True)
    pickle.dump(out, open('runs/B/' + '_'.join(map(str, out['arg'])) + '.pkl', 'wb'))


if __name__ == '__main__':
    main(*sys.argv[1:])
