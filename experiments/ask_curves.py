"""
Reading, calculating and asking: read_sums.py `learn` with gates, and then the learner asks for the sum of new pairs.

It never sees a class, so it can only ask in its own symbols: for the cell (u, v) on which its programs disagree, it takes
--each left and right curves that it reads as u and v, from the curves it already has, and is told the sum of every new
combination. Then programs and reader go on. It stops when all programs that fit say the same for all symbols in use,
or after --questions cells.

  how  most      the cell on which the different answers disagree most (every different answer has one vote)
       disputed  a random one of the cells on which at least two answers differ
       any       a random one of the cells that hardly ever came in training
       shown     asks nothing: as many labels, for new combinations of the same curves from the pairs of classes that are
                 shown anyway, always --questions times. Is it the choice that helps, or the labels?

  python ask_curves.py check
  python ask_curves.py ask --how most --data 50 --seed 1
"""
import argparse
import sys
import time

import numpy as np

import read_sums as rs

SUMS = rs.SUMS


def settings(b):
    """The options of read_sums.py in its main batch, gates and both orders left out"""
    return argparse.Namespace(form='gates', readers=1, tie=False, price=.1, symbols=16, gates=1024, depth=4, sharp=1.4, batch=2048,
                              tries=b.tries, first=.6, split=600, rounds=4, wrong=1., starts=4, search=b.search, keep='', data=b.data, pairs=b.pairs, seed=b.seed)


def different(programs, used):
    """The different answers of programs for the symbols in use, (answers, cells), with the shortest program first"""
    out = {}
    for g in sorted(programs, key=lambda g: g.cost + g.length):
        z = g.answers()
        out.setdefault(z[used].tobytes(), z)
    return np.array(list(out.values()))


def dispute(answers):
    """Share of the answers that do not say what most of them say, (symbols, symbols)"""
    return 1 - np.array([(answers == s).mean(0) for s in range(32)]).max(0)


def choose(how, answers, used, seen, asked, rng):
    """The next cell or None. seen: how often a cell came, against how often it would if all pairs were shown"""
    d = np.where(used & ~asked, dispute(answers), 0)
    if len(answers) == 1 or d.max() == 0:
        return None
    score = {'most': d, 'disputed': (d > 0) * 1., 'any': used & ~asked & (seen < .1)}[how] + 0.
    if score.max() == 0:
        return None
    return np.unravel_index((score + 1e-6 * rng.random(d.shape)).argmax(), d.shape)


def usual(rng, y, shown, n):
    """n new combinations of the curves whose classes are a shown pair, all such pairs equally likely"""
    cells = np.argwhere(shown)[rng.integers(0, shown.sum(), n)]
    return [np.array([rng.choice(np.flatnonzero(y == c)) for c in side]) for side in cells.T]


def ask(b):
    a, start = settings(b), time.perf_counter()
    X, y, Xt, yt, test, shown = rs.load(b.pairs, b.data, 25, True)
    n = b.pairs
    left, right = np.arange(n), n + np.arange(n)  # which curves make the pairs; the asked ones are added
    rng, pick = np.random.default_rng([b.seed, b.data]), np.random.default_rng([b.seed, b.data, 71])
    S, g, _, _ = rs.learn(a, X, y[:n] + y[n:], rng)
    pool, asked, questions, track, more = [g], np.zeros((16, 16), bool), [], [], 0

    def look():
        w = rs.wrong_cells(S, Xt, yt, shown)
        e = rs.errors(S, Xt, yt, test, shown)
        return w, e
    before = look()
    while True:
        # the rule in force does not explain away what was asked: there the sums speak for themselves
        if asked.any():
            S.F = S.F.copy()
            S.F[:, asked] = 1 / SUMS
            S.renew()
        N, price = S.cells(), min(5, a.wrong * 4000 / n)
        for g in pool:
            g.fit(N, rng, b.search // 2, price, hot=10.)
        for _ in range(b.starts):
            g = rs.Program(16, rng)
            g.fit(N, rng, b.search, price)
            pool.append(g)
        pool.sort(key=lambda g: g.cost + g.length)
        S.F = rs.rule_table(pool[0].answers())
        S.renew()
        for _ in range(b.between):
            S.step(rng)
        p = S.readers[0]
        said = np.concatenate([S.p[:, :S.n], S.p[:, S.H:S.H + S.n]], 1).argmax(0)[np.concatenate([np.arange(n), S.n + np.arange(n)])]
        share = np.bincount(said, minlength=16) / (2 * n)
        used = np.logical_and.outer(share > .01, share > .01)
        seen = N.sum(0) / np.maximum(1e-9, S.n * np.outer(share, share))
        fit = [g for g in pool if g.cost < pool[0].cost + 10]  # less than a gate of misfit more
        answers = different(fit, used)
        w = rs.wrong_cells(S, Xt, yt, shown)
        track.append(f'{len(answers)} answers, wrong {w[0]}+{len(w[1])}, {pool[0].length:.0f} nats')
        if b.talk:
            print(track[-1], ' '.join(w[1]), f'loss {S.loss:.0f} {time.perf_counter() - start:.0f} s', flush=True)
        keep = []  # the shortest program of every answer, four at most
        for g in fit:
            if not any((g.answers() == h.answers())[used].all() for h in keep):
                keep.append(g)
        pool = keep[:4]
        if b.how == 'shown':
            if more == b.questions:
                break
            more += 1
            l, r = usual(pick, y, shown, b.each)
            left, right = np.concatenate([left, l]), np.concatenate([right, r])
            S = rs.Sums([p.c], X[:, np.concatenate([left, right])], y[left] + y[right], S.F, a.sharp, a.batch)
            continue
        cell = choose(b.how, answers, used, seen, asked, pick) if len(questions) < b.questions else None
        if cell is None:
            break
        asked[cell] = True
        more += 1
        l, r = (pick.choice(np.flatnonzero(said == s), b.each) for s in cell)
        left, right = np.concatenate([left, l]), np.concatenate([right, r])
        kind = np.bincount(10 * y[l] + y[r], minlength=100)  # only to look at: which classes were these
        questions.append(int(kind.argmax()))
        track[-1] += f', asks {questions[-1]:02d} ({100 * kind.max() / b.each:.0f}%)'
        S = rs.Sums([p.c], X[:, np.concatenate([left, right])], y[left] + y[right], S.F, a.sharp, a.batch)
    w, e = look()
    known = shown.copy()
    known.ravel()[questions] = True
    t = yt[test['new']]
    P_ = rs.read(S.readers[0].c, Xt, S.readers[0].scale)
    bad = rs.says(P_[:, test['new'][:, 0]], P_[:, test['new'][:, 1]], S.F) != t.sum(1)
    never = ~known[t[:, 0], t[:, 1]]
    neither = never & ~known[t[:, 1], t[:, 0]]
    part = lambda z: f'{100 * bad[z].mean():.1f}%' if z.any() else '-'
    still = [z for z in w[1] if not known[int(z[0]), int(z[2])]]
    print(f'ask {b.how} | {b.pairs} pairs both orders out data {b.data} seed {b.seed} | {len(questions)} cells asked, {more * b.each} more labels: {" ".join(f"{q:02d}" for q in questions) or "-"} | '
          f'before: new cells wrong {len(before[0][1])} of 25, new {before[1][1]:.1f}% shown {before[1][0]:.1f}% | after: new cells wrong {len(w[1])} of 25, of {int((~known).sum())} never asked {len(still)} ({" ".join(w[1]) or "none"}), shown cells {w[0]} | '
          f'new {e[1]:.1f}% never asked {part(never)} nor mirror asked {part(neither)} shown {e[0]:.1f}% | {"; ".join(track)} | {time.perf_counter() - start:.0f} s')


def check():
    A = np.zeros((3, 16, 16), int)
    A[1, 2, 6] = A[2, 2, 6] = 7
    A[2, 3, 3] = 5
    A[1, 4, 4], A[2, 4, 4] = 1, 2
    used, asked, seen, rng = np.ones((16, 16), bool), np.zeros((16, 16), bool), np.ones((16, 16)), np.random.default_rng(0)
    assert np.isclose(dispute(A)[4, 4], 2 / 3) and np.isclose(dispute(A)[2, 6], 1 / 3) and dispute(A)[0, 0] == 0
    assert choose('most', A, used, seen, asked, rng) == (4, 4)
    assert {tuple(map(int, choose('disputed', A, used, seen, asked, rng))) for _ in range(99)} == {(2, 6), (3, 3), (4, 4)}
    seen[9, 9] = 0
    assert choose('any', A, used, seen, asked, rng) == (9, 9)
    asked[4, 4] = True
    assert choose('most', A, used, seen, asked, rng) in {(2, 6), (3, 3)}
    used[4], used[2], used[3] = False, False, False
    assert choose('most', A, used, seen, asked, rng) is None and choose('any', A[:1], used, seen, asked, rng) is None
    y, shown = rng.integers(0, 10, 500), rs.shown_pairs(50, 25, True)
    l, r = usual(rng, y, shown, 300)
    assert len(l) == 300 and shown[y[l], y[r]].all()
    print('the cells asked are the disputed ones, and the usual pairs are shown ones')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'ask'])
    p.add_argument('--how', choices=['most', 'disputed', 'any', 'shown'], default='most')
    p.add_argument('--data', type=int, default=50)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--pairs', type=int, default=4000)
    p.add_argument('--each', type=int, default=200, help='new combinations of curves for every question')
    p.add_argument('--questions', type=int, default=10)
    p.add_argument('--starts', type=int, default=8, help='new programs before every question')
    p.add_argument('--search', type=int, default=10_000_000)
    p.add_argument('--tries', type=int, default=80000, help='changes of the reader before the first question')
    p.add_argument('--between', type=int, default=2000, help='changes of the reader after every search')
    p.add_argument('--talk', action='store_true')
    b = p.parse_args()
    check() if b.mode == 'check' else ask(b)
