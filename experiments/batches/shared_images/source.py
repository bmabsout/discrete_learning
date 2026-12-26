"""PART A. One table g with k = 4 outputs, learned from photographs, drawings or both; equal totals. 
python source.py SEED learn SOURCE   (0 photographs, 1 drawings, 2 half and half), then
python source.py SEED test FAMILY N   (held, letters, photos; 10, 30, 100, 300). Every piece draws the same data in the same order.
Seed 7 is a smoke run: classes 0-5 and training files only, few tasks and rounds; nothing in it is new to the learner."""
import itertools, pickle, sys, time
from known_more import *
from nets import net_error, ridge_logistic
STARTS, ROUNDS, NS, DECAY = 3, 60, (10, 30, 100, 300), {10: .1, 30: .1, 100: .01, 300: .01}


def halves(both, rng, N=100):
    sets, spare = [], []
    for X, y in both:
        i = np.concatenate([rng.permutation(np.flatnonzero(y == s)) for s in (1, -1)]).reshape(2, -1); a, c = i[:, :N].ravel(), i[:, N:].ravel()
        sets.append((X[a], y[a])); spare.append((X[c], y[c]))
    return sets, spare


def main(seed, part, which, n=None):
    smoke = seed == 7; rng = np.random.default_rng(seed); data = Data('data', ['mnist', 'fashion', 'cifar'] + ['letters'] * (not smoke)); six = list(LEARN)
    held, test, letters, T, R = ((2, 3, 4, 5), 'train', ('mnist', six), 6, 6) if smoke else (HELD, 't10k', ('letters', list(range(26))), 40, ROUNDS)
    drawn = tasks_from(['mnist', 'fashion'], {'mnist': six, 'fashion': six}, T, rng); photo = tasks_from(['cifar'], {'cifar': six}, T, rng)
    learnt = {'photographs': photo, 'drawings': drawn, 'half and half': drawn[:T // 2] + photo[:T // 2]}
    of = lambda names: [(d, a, b_) for d in names for a, b_ in [((x,), (y,)) for x, y in itertools.combinations(held, 2)] + [((held[0], held[i]), tuple(h for j, h in enumerate(held) if j not in (0, i))) for i in (1, 2, 3)]]
    new = {'held': of(['mnist', 'fashion']), 'letters': tasks_from([letters[0]], {letters[0]: letters[1]}, 20, rng), 'photos': of(['cifar'])}
    P = {t: draw(data, t, 200, 'train', rng) for t in drawn + photo}
    trains = {(f, n): [draw(data, t, n, 'train', rng) for t in ts] for f, ts in new.items() for n in NS}; tests = {f: [draw(data, t, 500, test, rng) for t in ts] for f, ts in new.items()}
    A, S, log, seen, DIR = {}, singles(), {}, {}, 'runs/A'
    if part == 'learn':
        i = int(which); name, ts = list(learnt.items())[i]
        t0 = time.time(); sets, spare = halves([P[t] for t in ts], np.random.default_rng([seed, 5]))
        tried = [new_layer(sets, [], -1, 4, np.random.default_rng([seed, i, s]), rounds=R) for s in range(STARTS)]; e = [score([(-1, g)], spare)[0] for g in tried]
        A['learned: ' + name] = [(-1, tried[int(np.argmin(e))])]; order = greedy(spare, 4); A['best order: ' + name] = [(-1, S[n]) for n in order]
        log[name] = (e, order); seen[name] = np.bincount(np.concatenate([X.ravel() for X, _ in sets]), minlength=512); print(name, np.round(100 * np.array(e), 2), order, '%.0fs' % (time.time() - t0), flush=True)
        pickle.dump((A, log, seen), open(f'{DIR}/{seed}_learn{i}.pkl', 'wb')); return
    for i in range(3):
        for d, d2 in zip((A, log, seen), pickle.load(open(f'{DIR}/{seed}_learn{i}.pkl', 'rb'))): d.update(d2)
    A['four strong edges'] = [(-1, known('edges2', 4))]; A['random'] = [(-1, np.random.default_rng([seed, 40]).integers(0, 2, (4, 512)))]
    votes, linear = {}, {}
    for f, n in [(which, int(n))]:
        tr = trains[f, n]
        for name, layers in A.items():
            votes[name, f, n], linear[name, f, n] = [], []
            for (X, y), (X2, y2) in zip(tr, tests[f]):
                B, B2 = read(layers, X), read(layers, X2); votes[name, f, n].append(error(B2, y2, fit_dense(B, y, 1, .1)))
                w, b0 = ridge_logistic(B[:, :-1].astype(np.float64), y, DECAY[n]); m = y2 * (B2[:, :-1] @ w + b0); linear[name, f, n].append(float(np.mean((m < 0) + .5 * (m == 0))))
    pickle.dump(dict(seed=seed, A=A, log=log, votes=votes, linear=linear, learnt=learnt, new=new, seen=seen), open(f'{DIR}/{seed}_{which}{n}.pkl', 'wb'))


if __name__ == '__main__':
    main(int(sys.argv[1]), *sys.argv[2:])
