"""
The scored test. python scored.py SEED OUT.pkl [smoke]
g is learned from digits and clothes classes 0-5 (training files). New tasks: 'held' digits and clothes classes 6-9 (all 9 of each),
'letters' 20 random tasks, 'cifar' 20 random tasks, 'same' 12 other tasks of the learning classes. F_t for a new task: n images per
side of the training file; error on 500 per side of the official test file. smoke: only learning classes and training files.
"""
import itertools, pickle, sys, time
from shared_g import *
from nets import learn_net, net_error

FROZEN = dict(K=8, beta=.25, rounds=60, few=60, fresh=True, average=True)
READER, NS, N, KNOWN2 = (-1, .1), (10, 30, 100, 300), 100, KNOWN
NET = dict(hidden=16, lr=.01, decay=.1, steps=400)
DECAY = {10: .1, 30: .1, 100: .01, 300: .01}
R, H = form('place')


def main(seed, out, smoke):
    rng = np.random.default_rng(seed)
    data = Data('data', ['mnist', 'fashion'] + ([] if smoke else ['letters', 'cifar']))
    L = {'mnist': list(LEARN), 'fashion': list(LEARN)}
    every = tasks_from(['mnist', 'fashion'], L, 52, rng)
    learnt, new = every[:40], {'same': every[40:]}
    if not smoke:
        new['held'] = [(d, a, b) for d in L for a, b in [((x,), (y,)) for x, y in itertools.combinations(HELD, 2)] + [((6, 7), (8, 9)), ((6, 8), (7, 9)), ((6, 9), (7, 8))]]
        new['letters'] = tasks_from(['letters'], {'letters': list(range(26))}, 20, rng)
        new['cifar'] = tasks_from(['cifar'], {'cifar': list(range(10))}, 20, rng)
    sets = [draw(data, t, N, 'train', rng) for t in learnt]
    trains = {(f, n): [draw(data, t, n, 'train', rng) for t in ts] for f, ts in new.items() for n in NS}
    tests = {f: [draw(data, t, 500, 'train' if smoke else 't10k', rng) for t in ts] for f, ts in new.items()}
    G, seconds, start = {}, {}, lambda i: np.random.default_rng([seed, i])
    def add(name, f):
        t = time.time(); G[name] = f(); seconds[name] = time.time() - t; print(name, '%.1fs' % seconds[name], flush=True)
    go = lambda sets, i, **more: learn(sets, 2, 'place', start(i), **{**FROZEN, 'rule': 'votes', **more})
    add('shared40', lambda: go(sets, 1)); add('shared40 start 2', lambda: go(sets, 2))
    add('sum40', lambda: go(sets, 1, rule='sum')); add('half40', lambda: go(sets, 1, rule='half'))
    for T in (2, 5, 10, 20):
        add(f'shared{T}', lambda: go(sets[:T], 1))
    for j in range(3):
        add(f'one task {j}', lambda: go(sets[j:j + 1], 1))
    big = [draw(data, learnt[j], 4000, 'train', rng) for j in range(2)]        # as many images as 40 tasks have together
    for j in range(2):
        add(f'one task, all images {j}', lambda: go(big[j:j + 1], 1))
    add('shuffled40', lambda: go([(X, start(9 + j).permutation(y)) for j, (X, y) in enumerate(sets)], 1))
    for j in range(3):
        add(f'random {j}', lambda: start(100 + j).integers(0, 2, (2, 512)))
    for name in KNOWN2:
        add('known ' + name, lambda: known(name, 2))
    add('known pixel only', lambda: known('middle', 1))
    add('binary net', lambda: learn_net(sets, 2, start(3), True, **NET))
    real = learn_net(sets, 2, start(3), False, **NET)
    votes, linear = {}, {}
    t = time.time()
    for (f, n), tr in trains.items():
        for name, g in G.items():
            votes[name, f, n] = new_error(g, tr, tests[f], 'place', *READER)
            linear[name, f, n] = net_error(2. * g - 1, tr, tests[f], DECAY[n])
        linear['real net', f, n] = net_error(real, tr, tests[f], DECAY[n])
        own = [learn([s], 2, 'place', start(200 + j), **{**FROZEN, 'few': n}) for j, s in enumerate(tr)]       # n of its 2n images
        votes['own', f, n] = [new_error(g, [s], [e], 'place', *READER)[0] for g, s, e in zip(own, tr, tests[f])]
        linear['own', f, n] = [net_error(2. * g - 1, [s], [e], DECAY[n])[0] for g, s, e in zip(own, tr, tests[f])]
        print(f, n, '%.0fs' % (time.time() - t), flush=True)
    seen = np.bincount(np.concatenate([s[0].ravel() for s in sets]), minlength=512)
    pickle.dump(dict(seed=seed, G=G, real=real, votes=votes, linear=linear, seconds=seconds, learnt=learnt, new=new, seen=seen), open(out, 'wb'))


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2], len(sys.argv) > 3)
