"""After the scored test, not registered: does the simple description of g do its work? Hand-made pairs read by the same votes; and known sets with 4 outputs"""
import pickle, sys
from shared_g import *
from scored import READER
seed, out = int(sys.argv[1]), sys.argv[2]; NS = (10, 30, 100, 300)
rng = np.random.default_rng(seed); data = Data('data', ['mnist', 'fashion', 'letters', 'cifar']); D = pickle.load(open(f'runs/{seed}.pkl', 'rb'))
L = {'mnist': list(LEARN), 'fashion': list(LEARN)}; every = tasks_from(['mnist', 'fashion'], L, 52, rng); learnt = every[:40]
new = {'same': every[40:], 'held': D['new']['held'], 'letters': tasks_from(['letters'], {'letters': list(range(26))}, 20, rng), 'cifar': tasks_from(['cifar'], {'cifar': list(range(10))}, 20, rng)}
assert new == D['new']
sets = [draw(data, t, 100, 'train', rng) for t in learnt]
trains = {(f, n): [draw(data, t, n, 'train', rng) for t in ts] for f, ts in new.items() for n in NS}
tests = {f: [draw(data, t, 500, 't10k', rng) for t in ts] for f, ts in new.items()}
b = ((np.arange(512)[:, None] >> np.arange(9)) & 1).reshape(-1, 3, 3)
ud, lr = b[:, 0].sum(1) - b[:, 2].sum(1), b[:, :, 0].sum(1) - b[:, :, 2].sum(1)
flat, ink = abs(ud) >= abs(lr), b.sum((1, 2)) >= 4
G = {'flat + ink': [flat, ink], 'flat + middle': [flat, b[:, 1, 1]], 'flat (>) + ink': [abs(ud) > abs(lr), ink], 'flat alone': [flat], 'ink alone': [ink], '4 strong edges': known('edges2', 4), '4 edges': known('edges', 4), 'mixed, 4': known('mixed', 4)}
G = {a: np.array(g).astype(np.int64) for a, g in G.items()}; G['shared40'] = D['G']['shared40']
votes = {(a, f, n): new_error(g, tr, tests[f], 'place', *READER) for (f, n), tr in trains.items() for a, g in G.items()}
assert votes['shared40', 'letters', 30] == D['votes']['shared40', 'letters', 30]
pickle.dump(dict(seed=seed, votes=votes, new=new, G=G), open(out, 'wb'))
