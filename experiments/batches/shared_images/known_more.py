"""Single known functions, the described pair, and the best order found greedily on images of the learning tasks"""
from library import *
b = ((np.arange(512)[:, None] >> np.arange(9)) & 1).reshape(-1, 3, 3); total = b.sum((1, 2))
ud, lr = b[:, 0].sum(1) - b[:, 2].sum(1), b[:, :, 0].sum(1) - b[:, :, 2].sum(1)
DESCRIBED = np.array([abs(ud) > abs(lr), total >= 4]).astype(np.int64)


def singles():
    out = {f'{n}{o}': t for n in ('edges', 'edges2', 'lines') for o, t in enumerate(known(n, 4))}
    out |= {f'pixel{j}': b.reshape(-1, 9)[:, j] for j in (0, 2, 4, 6, 8)} | {f'ink>={c}': total >= c for c in range(1, 10)}
    out |= {'flat': abs(ud) > abs(lr), 'upright': abs(lr) > abs(ud), 'corner sum': abs(ud + lr) >= 3, 'corner difference': abs(ud - lr) >= 3}
    return {n: np.asarray(t).astype(np.int64)[None] for n, t in out.items()}


def score(layers, sets, few=30):
    """mean error of the reader on images of the learning tasks that no search has used: learned on `few` per side, tested on the rest.
    Images of `draw` lie side by side, so both parts are drawn from a fixed order"""
    out = []
    for X, y in sets:
        p = np.random.default_rng(len(y)).permutation(len(y)); a = np.r_[p[y[p] > 0][:few], p[y[p] < 0][:few]]; c = np.setdiff1d(p, a)
        B = read(layers, X); out.append(error(B[c], y[c], fit_dense(B[a], y[a], 1, .1)))
    return float(np.mean(out)), np.array(out)


def greedy(sets, size, start=()):
    """The known functions one at a time, always the one that lowers `score` most. -> names in order"""
    S, chosen = singles(), list(start)
    while len(chosen) < size:
        chosen.append(min((n for n in S if n not in chosen), key=lambda n: score([(-1, S[m]) for m in chosen + [n]], sets)[0]))
    return chosen
