"""
PART B: a world with a known answer that needs two layers. 14x14 pixels, one object in each quarter, drawn one pixel wide:
two corners in any of four directions whose two arms are 2 or 3 pixels long beyond the corner; two others: a bar of 4 lying or standing, a crossing,
or nothing; then noise. LL is a corner with both arms long, LS with one, SS with none. World 'matched': the corners are LL + SS or LS + LS, half each:
every 3x3 window then occurs equally often in both cases, so NO count of 3x3 functions can tell them apart. World 'free': every arm long or short by itself.
A task: [a #LL + b #bars lying + c #bars standing >= t], a in 1..3, b and c in -2..2, t giving the most even classes; only tasks where the best
answer that does not know #LL is wrong at least 15% of the time.
Known answer: g1 = (a row of 3 at the top or bottom of the window and nothing else; the same for columns); g2 = the first is on left or right AND the second above or below.
"""
import numpy as np
from library import window
KINDS = ('LL', 'LS', 'SS', 'lying', 'standing', 'crossing', 'none')


def shape(kind, rng):
    m = np.zeros((4, 4), np.int8)
    if kind in ('LL', 'LS', 'SS'):
        a, b = {'LL': (3, 3), 'SS': (2, 2), 'LS': (3, 2) if rng.integers(2) else (2, 3)}[kind]; m[0, :a + 1] = 1; m[:b + 1, 0] = 1
        m = m[:, ::-1] if rng.integers(2) else m
        return m[::-1] if rng.integers(2) else m
    if kind in ('lying', 'standing'):
        m[rng.integers(4)] = 1
        return m if kind == 'lying' else m.T
    if kind == 'crossing':
        r, c = rng.integers(0, 2, 2); m[r + 1, c:c + 3] = 1; m[r:r + 3, c + 1] = 1
    return m


def images(n, world, noise, rng):
    """-> codes (n, 144), how many of each kind (n, 7), pixels"""
    P, K = np.zeros((n, 14, 14), np.int8), np.zeros((n, 7), np.int64)
    for i in range(n):
        kinds = (['LL', 'SS'] if rng.integers(2) else ['LS', 'LS']) if world == 'matched' else [('SS', 'LS', 'LL')[rng.integers(2) + rng.integers(2)] for _ in range(2)]
        kinds += [KINDS[3 + rng.integers(4)] for _ in range(2)]
        for q, j in enumerate(rng.permutation(4)):
            r, c = 7 * (q // 2) + rng.integers(1, 3), 7 * (q % 2) + rng.integers(1, 3); P[i, r:r + 4, c:c + 4] = shape(kinds[j], rng); K[i, KINDS.index(kinds[j])] += 1
    P ^= (rng.random(P.shape) < noise).astype(np.int8)
    return window(P), K, P


def tasks(world, rng):
    """every task of the world, in random order: (weights of the seven kinds, t)"""
    K = images(6000, world, 0, np.random.default_rng(0))[1]; blind = K[:, 3] * 3 + K[:, 4]; out = []
    for a in (1, 2, 3):
        for b in range(-2, 3):
            for c in range(-2, 3):
                w = np.array([a, 0, 0, b, c, 0, 0]); s = K @ w; t = min(range(-6, 9), key=lambda v: abs(np.mean(s >= v) - .5)); l = s >= t
                wrong = sum(min((l & (blind == v)).sum(), (~l & (blind == v)).sum()) for v in range(9)) / len(l)
                if wrong >= .15 and min(l.mean(), 1 - l.mean()) >= .25: out.append((w, t))
    return [out[i] for i in rng.permutation(len(out))]


def truth():
    b = ((np.arange(512)[:, None] >> np.arange(9)) & 1).reshape(-1, 3, 3); r, c, three = b.sum(2), b.sum(1), b.sum((1, 2)) == 3
    return np.array([three & ((r[:, 0] == 3) | (r[:, 2] == 3)), three & ((c[:, 0] == 3) | (c[:, 2] == 3))]).astype(np.int64)


if __name__ == '__main__':
    from compose import true_layers, on
    rng = np.random.default_rng(0); C, K, P = images(12000, 'matched', 0, rng); H = np.stack([np.bincount(c, minlength=512) for c in C]).astype(float); a, b = H[K[:, 0] == 1], H[K[:, 0] == 0]
    s = H.any(0); z = (a.mean(0) - b.mean(0))[s] / np.sqrt(a.var(0) / len(a) + b.var(0) / len(b) + 1e-12)[s]
    print('kinds of window without noise', s.sum(), '| largest |z| of the difference in mean count', np.abs(z).max().round(2))
    for w in ('matched', 'free'):
        C, K, P = images(4000, w, 0, rng); n = on(true_layers(), C); print(w, 'tasks', len(tasks(w, rng)), '| places where the known g2 is on minus #LL:', np.unique(n[:, 2] - K[:, 0], return_counts=True))
        c = [np.linalg.lstsq(np.c_[n, np.ones(len(n))], K[:, j], rcond=None) for j in (3, 4)]; print('   bars from the three counts, largest error of a linear reading', [np.abs(np.c_[n, np.ones(len(n))] @ q[0] - K[:, 3 + j]).max().round(2) for j, q in enumerate(c)])
