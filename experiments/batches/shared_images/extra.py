"""Arms asked for after the design was registered; not scored. Same tasks, images and tests as scored.py (checked).
no fresh: F_t and g judged on the same images | equal total: T tasks with 8000 images together | digits only, clothes only: 20 tasks each"""
import itertools, pickle, sys
from shared_g import *
from nets import net_error
from scored import FROZEN, READER, N, DECAY
seed, out = int(sys.argv[1]), sys.argv[2]; NS = (10, 30, 100, 300)
rng = np.random.default_rng(seed); data = Data('data', ['mnist', 'fashion', 'letters', 'cifar'])
D = pickle.load(open(f'runs/{seed}.pkl', 'rb'))
L = {'mnist': list(LEARN), 'fashion': list(LEARN)}; every = tasks_from(['mnist', 'fashion'], L, 52, rng); learnt = every[:40]
new = {'same': every[40:], 'held': D['new']['held'], 'letters': tasks_from(['letters'], {'letters': list(range(26))}, 20, rng), 'cifar': tasks_from(['cifar'], {'cifar': list(range(10))}, 20, rng)}
assert new == D['new'] and learnt == D['learnt']
sets = [draw(data, t, N, 'train', rng) for t in learnt]
trains = {(f, n): [draw(data, t, n, 'train', rng) for t in ts] for f, ts in new.items() for n in NS}
tests = {f: [draw(data, t, 500, 't10k', rng) for t in ts] for f, ts in new.items()}
assert new_error(D['G']['shared40'], trains['letters', 30], tests['letters'], 'place', *READER) == D['votes']['shared40', 'letters', 30]
go = lambda sets, **more: learn(sets, 2, 'place', np.random.default_rng([seed, 1]), **{**FROZEN, 'rule': 'votes', **more})
G = {'no fresh images': go(sets, fresh=False, few=0)}
for T in (5, 20):
    G[f'equal total {T}'] = go([draw(data, t, 4000 // T, 'train', rng) for t in learnt[:T]])
G['digits only 20'], G['clothes only 20'], G['mixed 20'] = go(sets[0::2]), go(sets[1::2]), D['G']['shared20']
votes = {(a, f, n): new_error(g, tr, tests[f], 'place', *READER) for (f, n), tr in trains.items() for a, g in G.items()}
linear = {(a, f, n): net_error(2. * g - 1, tr, tests[f], DECAY[n]) for (f, n), tr in trains.items() for a, g in G.items()}
pickle.dump(dict(seed=seed, G=G, votes=votes, linear=linear, new=new), open(out, 'wb'))
