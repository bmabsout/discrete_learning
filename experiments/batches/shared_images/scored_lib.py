"""
The scored test of the library. python scored_lib.py SEED OUT.pkl [smoke]. Tasks, images and tests are drawn as in scored.py.
Every learned part has STARTS starts; the one with the lowest error on 100 further images per side of each LEARNING task is kept
(30 per side for the votes, the rest to judge). The same images choose the known functions and the networks' start.
"""
import itertools, pickle, sys, time
from known_more import *
from nets import learn_net, net_error

STARTS, ROUNDS, READER = 3, 60, (-1, .1)
NS, N, NET, DECAY = (10, 30, 100, 300), 100, dict(hidden=16, lr=.01, decay=.1, steps=400), {10: .1, 30: .1, 100: .01, 300: .01}
DEPTH = [((0, 'cross'), 2)]       # reads both outputs of the first layer at a place and its four neighbours


def main(seed, out, smoke):
    rng = np.random.default_rng(seed); data = Data('data', ['mnist', 'fashion'] + ([] if smoke else ['letters', 'cifar']))
    L = {'mnist': list(LEARN), 'fashion': list(LEARN)}; every = tasks_from(['mnist', 'fashion'], L, 52, rng); learnt, new = every[:40], {'same': every[40:]}
    if not smoke:
        new['held'] = [(d, a, b) for d in L for a, b in [((x,), (y,)) for x, y in itertools.combinations(HELD, 2)] + [((6, 7), (8, 9)), ((6, 8), (7, 9)), ((6, 9), (7, 8))]]
        new['letters'] = tasks_from(['letters'], {'letters': list(range(26))}, 20, rng); new['cifar'] = tasks_from(['cifar'], {'cifar': list(range(10))}, 20, rng)
    both = [draw(data, t, 200, 'train', rng) for t in learnt]; sets, spare = [], []
    for X, y in both:       # half of each side's images to learn, the other half to choose
        i = np.concatenate([rng.permutation(np.flatnonzero(y == s)) for s in (1, -1)]).reshape(2, -1)
        a, b_ = i[:, :N].ravel(), i[:, N:].ravel(); sets.append((X[a], y[a])); spare.append((X[b_], y[b_]))
    five = [draw(data, t, 800, 'train', rng) for t in learnt[:5]]
    trains = {(f, n): [draw(data, t, n, 'train', rng) for t in ts] for f, ts in new.items() for n in NS}
    tests = {f: [draw(data, t, 500, 'train' if smoke else 't10k', rng) for t in ts] for f, ts in new.items()}
    A, chosen, log = {}, {}, []
    def best(name, layers, source, k, tag, learnt_sets=sets, spare_sets=spare):
        """one more layer, the best of STARTS starts"""
        t, tried = time.time(), []
        for s in range(STARTS):
            g = new_layer(learnt_sets, layers, source, k, np.random.default_rng([seed, tag, s]), rounds=ROUNDS)
            tried.append((*score(layers + [(source, g)], spare_sets), g))
        i = int(np.argmin([x[0] for x in tried])); before = score(layers, spare_sets) if layers else (.5, np.full(len(spare_sets), .5))
        log.append((name, [x[0] for x in tried], before[0], int((tried[i][1] < before[1]).sum()), int((tried[i][1] > before[1]).sum())))
        print(name, 'errors of the starts', np.round([100 * x[0] for x in tried], 2), 'before %.2f' % (100 * before[0]), 'tasks better %d worse %d' % log[-1][3:], '%.0fs' % (time.time() - t), flush=True)
        return layers + [(source, tried[i][2])]
    A['library 2'] = best('library 2', [], -1, 2, 1); A['library 4'] = best('library 4', A['library 2'], -1, 2, 2); A['library 6'] = best('library 6', A['library 4'], -1, 2, 3)
    layers = A['library 2']
    for i, (source, k) in enumerate(DEPTH):
        layers = best(f'depth, step {i}', layers, source, k, 10 + i)
    A['depth 4'] = layers
    A['library 4 + composed'] = best('library 4 + composed', A['library 4'], (0, 'cross'), 2, 12)
    A['one table 4'] = best('one table 4', [], -1, 4, 20); A['one table 6'] = best('one table 6', [], -1, 6, 21)
    five_lib = best('5 tasks, 2', [], -1, 2, 30, five, spare[:5]); A['5 tasks, equal data, 4'] = best('5 tasks, 4', five_lib, -1, 2, 31, five, spare[:5])
    A['random 4'] = [(-1, np.random.default_rng([seed, 40]).integers(0, 2, (4, 512)))]
    A['library 2 + random, composed'] = A['library 2'] + [(s, np.random.default_rng([seed, 41, i]).integers(0, 2, (k, 512))) for i, (s, k) in enumerate(DEPTH)]
    S, order = singles(), greedy(spare, 6); print('known functions in the best order', order, flush=True)
    for k in (2, 4, 6):
        A[f'known, best order {k}'] = [(-1, S[n]) for n in order[:k]]
    A['four strong edges'] = [(-1, known('edges2', 4))]; A['described pair'] = [(-1, DESCRIBED)]
    A['described + two strong edges'] = [(-1, DESCRIBED), (-1, known('edges2', 2))]
    nets = {}
    for k in (4, 6):
        for binary in (True, False):
            tried = [learn_net(sets, k, np.random.default_rng([seed, 50 + k, s]), binary, **NET) for s in range(STARTS)]
            if binary:
                A[f'binary network {k}'] = [(-1, min(tried, key=lambda g: score([(-1, g)], spare)[0]))]
            else:
                def judge(T):
                    pairs = []
                    for X, y in spare:
                        p = np.random.default_rng(len(y)).permutation(len(y)); a = np.r_[p[y[p] > 0][:30], p[y[p] < 0][:30]]; c = np.setdiff1d(p, a); pairs.append(((X[a], y[a]), (X[c], y[c])))
                    return np.mean(net_error(T, *zip(*pairs), .1))
                nets[f'real network {k}'] = min(tried, key=judge)
    votes, linear = {}, {}
    from nets import ridge_logistic
    for (f, n), tr in trains.items():
        t = time.time()
        for name, layers in A.items():
            votes[name, f, n], linear[name, f, n] = [], []
            for (X, y), (X2, y2) in zip(tr, tests[f]):
                B, B2 = read(layers, X), read(layers, X2)
                votes[name, f, n].append(error(B2, y2, fit_dense(B, y, 1, READER[1])))
                w, b0 = ridge_logistic(B[:, :-1].astype(np.float64), y, DECAY[n]); m = y2 * (B2[:, :-1] @ w + b0); linear[name, f, n].append(float(np.mean((m < 0) + .5 * (m == 0))))
        for name, T in nets.items():
            linear[name, f, n] = net_error(T, tr, tests[f], DECAY[n])
        print(f, n, '%.0fs' % (time.time() - t), flush=True)
    seen = np.bincount(np.concatenate([s[0].ravel() for s in sets]), minlength=512)
    pickle.dump(dict(seed=seed, A=A, nets=nets, order=order, log=log, votes=votes, linear=linear, learnt=learnt, new=new, seen=seen), open(out, 'wb'))


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2], len(sys.argv) > 3)
