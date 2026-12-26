"""
The two shifts of an image, found and not given. The 14x14 pixels of MNIST or Fashion-MNIST come in one unknown random
order. Can the maps "one to the right" and "one down" be found from the images alone, and does a circuit that is shared
along the found maps learn as well as with the true ones?

Known: neighbours are the pixels that depend most on each other, and a layout follows from that (Le Roux, Bengio, Lamblin,
Joliveau, Kegl 2007: correlations, Isomap, pixels with less than 15% of the largest deviation left out, as here). Found
translations then used for shared weights: Lassance, Vialatte, Gripon 2018 (CIFAR-10, networks). Here instead of Isomap:
partial correlations, and a search for the places on a grid that puts the most of them side by side.

  layout   the search. Energy = sum of the partial correlations of pixels side by side. The best energy of several starts
           is taken, the truth only judges it afterwards. Rotated and mirrored layouts count as right
  rename   the other route, as for the curves (batches/logs/shift_found_from_bits.txt): a renaming s of the pixels so
           that the correlation of p and q equals that of s(p) and s(q). What do shift, mirror, half turn cost?
  learn    a circuit on the places that --places says:
             given    the true places of all pixels
             found    by `layout`, from the same images, without labels. Pixels without a place are not read
             random   the found places, dealt out at random: a wrong layout handed in as if found
             nothing  no places: one circuit that reads the bits of all pixels, nothing is shared
           --version free: windows, but a circuit of its own at every position
           --along: windows in a part of the image are read mirrored, turned or transposed, as if the circuit were shared
           along that map and not along the shifts alone
  blocks   nats to predict each next block of labels from a circuit learned on the labels before (prequential.py)

What is told: that there are two directions, that the grid is 14 wide, and that one pixel is one number (the averaging
from 28x28 has used the true places). The 2000 tuning images judge, never the official test images.

  python image_shifts.py check
  python image_shifts.py layout --folder DIR --images fashion --examples 1000
  python image_shifts.py learn --folder DIR --images fashion --places found
"""
import argparse
import os
import sys
import time

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import shortest_path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.environ.get('EXPERIMENTS', HERE)]
from discover_sharing import Shared, learn
from images import TUNING, add_pairs, compared, differences, inner, offset, predict, read, regions, windows

SIDE = 14
COMPARE = [offset(f'{way}{k}') for k in (1, 2) for way in ('right', 'down', 'diag', 'anti')]


# ---------------------------------------------------------------- the images, in an unknown order

def shuffled(folder, name, examples, seed):
    """Images (examples, 196) and labels to learn, the tuning images and labels, and where[k] = true cell of pixel k"""
    x, y = read(folder, name, 'train')
    order, where = np.random.default_rng(0).permutation(len(x)), np.random.default_rng([seed, 196]).permutation(SIDE ** 2)
    x, xt = (x[i].reshape(-1, SIDE, 2, SIDE, 2).mean((2, 4)).reshape(len(i), -1)[:, where] for i in (order[TUNING:TUNING + examples], order[:TUNING]))
    return x, y[order[TUNING:TUNING + examples]], xt, y[order[:TUNING]], where


# ---------------------------------------------------------------- places from the images

def alive(x, share=.15):
    """Pixels that say something: their deviation is at least this share of the largest (Le Roux et al.)"""
    sd = x.std(0)
    return np.flatnonzero(sd >= share * sd.max())


def partial(C, examples):
    """Correlation of two pixels when all others are known. The shrinkage only depends on pixels per image"""
    K = np.linalg.inv(C + .1 * np.sqrt(len(C) / examples) * np.eye(len(C)))
    d = 1 / np.sqrt(np.diag(K))
    R = -K * d[:, None] * d
    np.fill_diagonal(R, 0)
    return R


def steps_apart(P):
    return np.abs(P[:, None] - P[None]).sum(-1)


def energy(R, P):
    return float(R[steps_apart(P) == 1].sum() / 2)


def rough(R, side):
    """A start: path lengths along strong partial correlations, a plane from them (Isomap), the nearest free cells"""
    n, k = len(R), 3
    D = np.full((n, n), np.inf)
    while not np.isfinite(D).all():
        G, i, j = np.zeros((n, n)), np.repeat(np.arange(n), k), np.argsort(-R, 1)[:, :k].ravel()
        G[i, j] = 1 / np.sqrt(np.clip(R[i, j], .02, 1))
        D, k = shortest_path(np.maximum(G, G.T), directed=False), k + 1
    H = np.eye(n) - 1 / n
    w, v = np.linalg.eigh(-.5 * H @ D ** 2 @ H)
    X = v[:, -2:] * np.sqrt(w[-2:])
    X *= np.sqrt(n / 12) / X.std(0).prod() ** .5  # as spread out as a full square of n cells
    cells, best = np.argwhere(np.ones((side, side))) - (side - 1) / 2, (-np.inf, None)
    for turn in np.arange(18) * np.pi / 36:
        Y = X @ np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        c = linear_sum_assignment(((Y[:, None] - cells) ** 2).sum(-1))[1]
        P = np.stack([c // side, c % side], 1)
        best = max(best, (energy(R, P), P), key=lambda b: b[0])
    return best[1]


@njit(cache=True)
def _beside(R, G, p, i, j, skip):
    s = 0.
    for q in (G[i - 1, j], G[i + 1, j], G[i, j - 1], G[i, j + 1]):
        if q >= 0 and q != skip:
            s += R[p, q]
    return s


@njit(cache=True)
def anneal(R, near, P, side, steps, hot, cold, seed):
    """Exchange the contents of two cells (a pixel or nothing), at a falling temperature. Returns the best places seen"""
    np.random.seed(seed)
    n, G, P = len(R), -np.ones((side + 2, side + 2), np.int64), P + 1
    for p in range(n):
        G[P[p, 0], P[p, 1]] = p
    now, best, keep = 0., 0., P.copy()
    for k in range(steps):
        heat, p = hot * (cold / hot) ** (k / steps), np.random.randint(n)
        i, j = P[p]
        if np.random.random() < .7:  # to a side of a pixel that it depends on
            a, b = P[near[p, np.random.randint(near.shape[1])]]
            w = np.random.randint(4)
            a, b = a + (w == 0) - (w == 1), b + (w == 2) - (w == 3)
        else:
            a, b = i + np.random.randint(-2, 3), j + np.random.randint(-2, 3)
        if a < 1 or b < 1 or a > side or b > side or (a == i and b == j):
            continue
        q = G[a, b]
        gain = _beside(R, G, p, a, b, q) - _beside(R, G, p, i, j, q)
        if q >= 0:
            gain += _beside(R, G, q, i, j, p) - _beside(R, G, q, a, b, p)
        if gain >= 0 or np.random.random() < np.exp(gain / heat):
            G[a, b], G[i, j], P[p] = p, q, (a, b)
            if q >= 0:
                P[q] = (i, j)
            now += gain
            if now > best + 1e-9:
                best, keep = now, P.copy()
    return keep - 1


def layout(x, starts=16, steps=50_000_000, side=24):
    """Pixels that say something, their places (pixels, 2), and the energy of every start"""
    ok = alive(x)
    R = partial(np.corrcoef(x[:, ok].T), len(x))
    first, near = rough(R, side), np.argsort(-R, 1)[:, :4]
    tries = [anneal(R, near, first, side, steps, .3 if s % 2 else .5, .01, s) for s in range(starts)]
    e = [energy(R, P) for P in tries]
    return ok, tries[int(np.argmax(e))], e, R


def kept(P, true):
    """Share of the true neighbours (right, down) that are neighbours in the same direction everywhere in P, best of the 8 turns and mirrors"""
    d, best = true[None] - true[:, None], (0., 0.)
    pairs = [np.argwhere((d == o).all(-1)) for o in ((0, 1), (1, 0))]
    for Q in (P, P[:, ::-1]):
        for turn in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            Z = Q * turn
            best = max(best, tuple(float((Z[ij[:, 1]] - Z[ij[:, 0]] == o).all(1).mean()) for ij, o in zip(pairs, ((0, 1), (1, 0)))), key=sum)
    return best


def grid(ok, P, pixels=SIDE ** 2):
    """(14, 14) number of the pixel in each cell, -1 for nothing. The 14x14 cells that hold the most pixels, in their middle"""
    best = max(((((P >= (i, j)) & (P < (i + SIDE, j + SIDE))).all(1).sum(), i, j) for i in range(-SIDE, 30) for j in range(-SIDE, 30)))[0]
    good = [(i, j) for i in range(-SIDE, 30) for j in range(-SIDE, 30) if ((P >= (i, j)) & (P < (i + SIDE, j + SIDE))).all(1).sum() == best]
    i, j = sorted(good)[len(good) // 2]
    rows, columns = sorted({g[0] for g in good}), sorted({g[1] for g in good})
    if (rows[len(rows) // 2], columns[len(columns) // 2]) in good:
        i, j = rows[len(rows) // 2], columns[len(columns) // 2]
    out, inside = np.full((SIDE, SIDE), -1), ((P >= (i, j)) & (P < (i + SIDE, j + SIDE))).all(1)
    out[tuple((P[inside] - (i, j)).T)] = np.asarray(ok)[inside]
    return out


def place(x, cells):
    """Images (examples, 14, 14) from the pixels in their cells, 0 where there is nothing"""
    return np.where(cells < 0, 0, x[:, cells])


# ---------------------------------------------------------------- a renaming of the pixels that keeps all correlations

def cost(C, s):
    """Squared mismatch of correlations under the renaming s (-1: no image), relative to their squared size, over pairs with an image"""
    p = np.flatnonzero(s >= 0)
    off = ~np.eye(len(p), dtype=bool)
    A, B = C[np.ix_(p, p)][off], C[np.ix_(s[p], s[p])][off]
    return float(((A - B) ** 2).sum() / ((A ** 2).sum() + (B ** 2).sum()) * 2)


def known_maps(true):
    """The maps of the live pixels onto themselves that we can name"""
    at = {tuple(c): k for k, c in enumerate(true)}
    make = lambda f: np.array([at.get(tuple(f(*c)), -1) for c in true])
    m, out = SIDE - 1, {}
    for name, f in dict(right=lambda i, j: (i, j + 1), left=lambda i, j: (i, j - 1), down=lambda i, j: (i + 1, j), up=lambda i, j: (i - 1, j)).items():
        out[name] = make(f)
    for name, f in dict(left_right=lambda i, j: (i, m - j), up_down=lambda i, j: (m - i, j), half_turn=lambda i, j: (m - i, m - j), transposed=lambda i, j: (j, i)).items():
        # the axis of the mirror that fits the live pixels best need not be the middle of the image
        shifts = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
        out[name] = max((make(lambda i, j: tuple(np.add(f(i, j), t))) for t in shifts), key=lambda s: (s >= 0).sum())
    return out


def along(P, move):
    """The renaming 'one step along' of a layout, -1 where the next cell is empty"""
    at = {tuple(c): k for k, c in enumerate(P)}
    return np.array([at.get(tuple(c + move), -1) for c in P])


def along_mirror(P, axis):
    """The mirror image of a layout around the axis that gives most pixels an image"""
    at, out = {tuple(c): k for k, c in enumerate(P)}, []
    for twice in range(2 * P[:, axis].min(), 2 * P[:, axis].max() + 1):
        Q = P.copy()
        Q[:, axis] = twice - Q[:, axis]
        out.append(np.array([at.get(tuple(c), -1) for c in Q]))
    return max(out, key=lambda s: (s >= 0).sum())


def rename(C, a, b, missing, rounds=12):
    """From the guess that a goes to b, assignments that grow from the surest pixels. No pixel stays, `missing` pixels have no image"""
    n, s, stay = len(C), np.full(len(C), -1), 1e6 * np.eye(len(C))
    s[a], size = b, np.geomspace(4, n - missing, rounds - 2).astype(int).tolist() + [n - missing] * 2
    for many in size:
        q = np.flatnonzero(s >= 0)
        A, B = C[:, q], C[:, s[q]]
        M = ((A ** 2).sum(1)[:, None] + (B ** 2).sum(1) - 2 * A @ B.T) / len(q) + stay
        i, x = linear_sum_assignment(M)
        sure = np.argsort(M[i, x])[:many]
        s = np.full(n, -1)
        s[i[sure]] = x[sure]
    return s


# ---------------------------------------------------------------- the learner

def inputs(x, xt, cells, bits, window=6, stride=2):
    """Bits (inputs, examples, positions) for both sets, and the region of every position. cells None: all pixels at one position"""
    levels = np.quantile(x[x > 0], np.arange(1, bits + 1) / (bits + 1))
    if cells is None:
        return *(np.concatenate([z.T > l for l in levels]).astype(np.uint8)[:, :, None] for z in (x, xt)), np.zeros(1, int)
    small = [place(z, cells) for z in (x, xt)]
    pairs, out = [compared(*small, move, 2) for move in COMPARE], []
    for k, z in enumerate(small):
        W, at = windows(np.stack([z > l for l in levels]).astype(np.uint8).transpose(0, 2, 3, 1), window, stride)
        out.append(add_pairs(W, at, window, [b[k] for b in pairs], COMPARE))
    return *out, regions(at, 2)


ALONG = ('shift', 'mirror', 'updown', 'turn', 'transposed', 'any')


def turned(at, along, seed=1):
    """
    For each window how it is read: (transposed, rows backwards, columns backwards). A map that carries one part of the
    image onto another also turns the windows there: 'mirror' the right half, 'updown' the lower half, 'turn' the lower
    half by 180 degrees, 'transposed' above the diagonal. 'any': a random one of the 8 ways for each window, a control
    """
    at = np.asarray(at)
    middle = (at.min(0) + at.max(0)) / 2
    low, right = (at > middle).T
    no = np.zeros(len(at), bool)
    if along == 'any':
        return np.random.default_rng([seed, 8]).integers(0, 2, (len(at), 3)).astype(bool)
    return np.stack({'shift': (no, no, no), 'mirror': (no, no, right), 'updown': (no, low, no), 'turn': (no, low, low), 'transposed': (at[:, 1] > at[:, 0], no, no)}[along], 1)


def inputs_along(x, xt, cells, bits, along, seed=1, window=6, stride=2):
    """As inputs, but every window is read the way that `along` says"""
    levels = np.quantile(x[x > 0], np.arange(1, bits + 1) / (bits + 1))
    small = [place(z, cells) for z in (x, xt)]
    at = [(i, j) for i in range(0, SIDE - window + 1, stride) for j in range(0, SIDE - window + 1, stride)]
    limits = []
    for move in COMPARE:
        D = differences(small[0], move)
        D = D[~np.isnan(D) & (D != 0)]
        limits.append(np.quantile(D, np.arange(1, 3) / 3))
    out = []
    for z in small:
        W = []
        for (i, j), (swap, rows, columns) in zip(at, turned(at, along, seed)):
            v = z[:, i:i + window, j:j + window]
            v = v.transpose(0, 2, 1) if swap else v
            v = v[:, ::-1 if rows else 1, ::-1 if columns else 1]
            w = [(v > l).reshape(len(z), -1).T for l in levels]
            for move, limit in zip(COMPARE, limits):
                D = differences(v, move)[(slice(None), *inner(move, window))].reshape(len(z), -1).T
                w += [D >= l for l in limit]
            W.append(np.concatenate(w).astype(np.uint8))
        out.append(np.stack(W, -1))
    return *out, regions(at, 2)


def circuit(a, W, y, region, steps, seed):
    price, together = {'fixed': (1000., True), 'free': (0., False)}[a.version]
    rng = np.random.default_rng(seed)
    m = Shared(len(W), 10, a.gates // 4, 4, W.shape[2], rng, region=region)
    m.free = True
    return m, learn(m, W, y, rng, steps, a.pick, price=price, sharp0=a.sharp0, sharp=a.sharp, together=together, single=True)


def cells_for(a, x, where):
    """(cells or None, words about them)"""
    if a.places == 'nothing':
        return None, ''
    if a.places == 'given':
        return np.argsort(where).reshape(SIDE, SIDE), ''
    ok, P, _, _ = layout(x[:a.unlabeled] if a.unlabeled else x, a.starts)
    cells = grid(ok, P)
    words = 'right %.2f down %.2f kept, %d of %d pixels placed' % (*kept(P, np.stack(np.divmod(where[ok], SIDE), 1)), (cells >= 0).sum(), len(ok))
    if a.places == 'random':
        cells[cells >= 0] = np.random.default_rng([a.seed, 7]).permutation(cells[cells >= 0])
        words = 'dealt out at random'
    return cells, words


def run(a):
    x, y, xt, yt, where = shuffled(a.folder, a.images, a.examples, a.seed)
    cells, words = cells_for(a, x, where)
    W, Wt, region = inputs(x, xt, cells, a.bits) if a.along == 'shift' else inputs_along(x, xt, cells, a.bits, a.along, a.seed)
    circuit(a, W[:, :200], y[:200], region, 3, 1)  # compile outside the measured time
    start = time.perf_counter()
    m, live = circuit(a, W, y, region, a.steps, a.seed)
    took = time.perf_counter() - start
    train, tuning = (100 * (predict(m, w) != l).mean() for w, l in ((W, y), (Wt, yt)))
    print(f'{a.images} {a.places} {a.version}{'' if a.along == 'shift' else ' along ' + a.along} examples {a.examples} seed {a.seed} | gates {a.gates} pick {a.pick} steps {a.steps} | tuning {tuning:.2f}% train {train:.2f}% | {len(region)} positions {len(W)} inputs | {took:.0f} s | {words}', flush=True)


def blocks(a):
    """As run in prequential.py: every block of labels is paid with a circuit learned on the labels before it"""
    from prequential import Mixture, ends
    x, y, xt, yt, where = shuffled(a.folder, a.images, a.examples, a.seed)
    cells, words = cells_for(a, x, where)  # from all images, but no label
    W, Wt, region = inputs(x, xt, cells, a.bits) if a.along == 'shift' else inputs_along(x, xt, cells, a.bits, a.along, a.seed)
    mix, total, lines, start, begin = Mixture(), 0., [], 0, time.perf_counter()
    for k, end in enumerate(ends(a.examples)):
        if not k:
            nats, wrong = np.full(end, np.log(10)), 90.
        else:
            m, _ = circuit(a, W[:, :start], y[:start], region, a.steps, a.seed * 1000 + k)
            unit = 1 / (m.c.votes * m.P) ** .5
            nats, wrong = mix.pay(m.run(W[:, start:end]) * unit, y[start:end]), 100 * (predict(m, Wt) != yt).mean()
        total += nats.sum()
        lines.append(f'{end}: {total:.0f} per {nats.mean():.3f} tuning {wrong:.1f}')
        start = end
    print(f'{a.images} {a.places} {a.version}{'' if a.along == 'shift' else ' along ' + a.along} blocks to {a.examples} seed {a.seed} | gates {a.gates} pick {a.pick} steps {a.steps} | total {total:.0f} nats', *lines, f'{time.perf_counter() - begin:.0f} s', words, sep=' | ', flush=True)


def show_layout(a):
    x, _, _, _, where = shuffled(a.folder, a.images, 58000, a.seed)
    x = x[np.random.default_rng([a.seed, 3]).permutation(len(x))[:a.examples]]  # other images for every seed
    start = time.perf_counter()
    ok, P, e, R = layout(x, a.starts)
    true = np.stack(np.divmod(where[ok], SIDE), 1)
    first = kept(rough(R, 24), true)
    each = kept(P, true)
    top = np.triu(np.ones_like(R, bool), 1)
    many = (steps_apart(true)[top] == 1).sum()
    strongest = [100 * (steps_apart(true)[top][np.argsort(-M[top])[:many]] == 1).mean() for M in (np.corrcoef(x[:, ok].T), R)]
    print(f'{a.images} {a.examples} images order {a.seed} | {len(ok)} pixels | strongest pairs that are neighbours: correlation {strongest[0]:.0f}% partial {strongest[1]:.0f}% | Isomap kept {first[0]:.2f} {first[1]:.2f}'
          f' | found kept {each[0]:.3f} {each[1]:.3f} | energy {max(e):.2f} true {energy(R, true):.2f}, {sum(v > max(e) - .01 for v in e)} of {len(e)} starts reach it | cost of the two found shifts {cost(R, along(P, np.array((0, 1)))):.3f} {cost(R, along(P, np.array((1, 0)))):.3f}, true {cost(R, along(true, np.array((0, 1)))):.3f} {cost(R, along(true, np.array((1, 0)))):.3f}, found mirrors {cost(R, along_mirror(P, 0)):.3f} {cost(R, along_mirror(P, 1)):.3f} | {time.perf_counter() - start:.0f} s', flush=True)


def show_rename(a):
    x, _, _, _, where = shuffled(a.folder, a.images, a.examples, a.seed)
    ok, start = alive(x), time.perf_counter()
    C = np.corrcoef(x[:, ok].T)
    if a.partial:
        C = partial(C, a.examples)
    maps, rng, n = known_maps(np.stack(np.divmod(where[ok], SIDE), 1)), np.random.default_rng(a.seed), len(ok)
    missing = int(round(n ** .5))
    print(f'{a.images} {a.examples} images order {a.seed} {"partial " if a.partial else ""}correlations | {n} pixels | cost of known maps: ' + ' '.join(f'{k} {cost(C, s):.3f} ({(s >= 0).sum()})' for k, s in maps.items())
          + f' random {cost(C, rng.permutation(n)):.2f}')
    R = C if a.partial else partial(C, a.examples)
    guesses = [(p, q) for p in range(n) for q in np.argsort(-R[p])[:4]] + [tuple(rng.choice(n, 2, replace=False)) for _ in range(4 * n)]
    tried, seen = [rename(C, p, q, missing) for p, q in guesses], []
    found = sorted((cost(C, s), k) for k, s in enumerate(tried))
    for c, k in found:
        s = tried[k]
        name, share = max(((m, float((s == t)[s >= 0].mean())) for m, t in maps.items()), key=lambda v: v[1])
        if all((s != t).mean() > .2 for t in seen):
            seen.append(s)
            print(f'  found: cost {c:.3f}, equals {name} at {100 * share:.0f}% of the pixels, from a neighbour as guess: {k < 4 * n}')
        if len(seen) == 6:
            break
    print(f'  {len(guesses)} guesses, {time.perf_counter() - start:.0f} s', flush=True)


def check():
    rng = np.random.default_rng(0)
    # a field where every pixel depends on its neighbours in the same way: places and renaming are found exactly
    side, E = 9, 4000
    cells = np.argwhere(np.ones((side, side)))
    K = np.eye(side ** 2) - .23 * (steps_apart(cells) == 1)
    x = (np.linalg.cholesky(np.linalg.inv(K)) @ rng.normal(size=(side ** 2, E))).T
    where = rng.permutation(side ** 2)
    ok, P, e, R = layout(x[:, where], 4, 5_000_000)
    true = cells[where]
    assert len(ok) == side ** 2 and kept(P, true) == (1., 1.) and abs(max(e) - energy(R, true)) < 1e-9
    # the partial correlations are those of the field, and energies equal a plain sum
    assert abs(partial(np.linalg.inv(K), 1e12)[0, 1] - .23) < 1e-4
    slow = sum(R[p, q] for p in range(81) for q in range(p) if sorted(np.abs(P[p] - P[q])) == [0, 1])
    assert abs(slow - max(e)) < 1e-9
    # the judge: turned and mirrored layouts are right, exchanged pixels are not, a random one keeps next to nothing
    for Q in (true[:, ::-1] * (1, -1) + 3, -true):
        assert kept(Q, true) == (1., 1.)
    Q = true.copy()
    Q[[0, 40]] = Q[[40, 0]]
    assert min(kept(Q, true)) < 1 and max(kept(rng.permutation(true), true)) < .1
    # annealing never loses a pixel and never returns less than its start
    start = rng.permutation(np.argwhere(np.ones((12, 12))))[:81]
    out = anneal(R, np.argsort(-R, 1)[:, :4], start, 12, 20000, .3, .01, 1)
    assert len({tuple(c) for c in out}) == 81 and out.min() >= 0 and out.max() < 12 and energy(R, out) >= energy(R, start)
    # images: with the given places the true picture comes back; with others only the order changes
    z = rng.integers(1, 9, (5, 196)).astype(float)
    where = rng.permutation(196)
    given = np.argsort(where).reshape(14, 14)
    assert (place(z[:, where], given) == z.reshape(5, 14, 14)).all()
    live = np.flatnonzero((where // 14 > 1) & (where % 14 > 2))
    cells = grid(live, np.stack(np.divmod(where[live], 14), 1) + (5, 2))
    assert (cells >= 0).sum() == len(live) and set(cells[cells >= 0]) == set(live)
    assert kept(np.argwhere(cells >= 0), np.stack(np.divmod(where[cells[cells >= 0]], 14), 1)) == (1., 1.)
    # inputs equal those of images.py for the true order
    W, Wt, region = inputs(z[:, where], z[:3, where], given, 2)
    levels = np.quantile(z, [1 / 3, 2 / 3])
    V, at = windows(np.stack([z.reshape(5, 14, 14) > l for l in levels]).astype(np.uint8).transpose(0, 2, 3, 1), 6, 2)
    assert (W[:72] == V).all() and W.shape == (72 + 2 * sum((6 - abs(i)) * (6 - abs(j)) for i, j in COMPARE), 5, 25) and (Wt == W[:, :3]).all() and list(np.bincount(region)) == [9, 6, 6, 4]
    N, _, _ = inputs(z[:, where], z[:3, where], None, 2)
    assert N.shape == (392, 5, 1) and all((N[196 * k + p, :, 0] == (z[:, where[p]] > levels[k])).all() for k in (0, 1) for p in range(196))
    # windows read another way: without turning as before; an image that is its own mirror image gives the same bits left and right
    r = rng.random((6, 196))
    assert all((u == v).all() for u, v in zip(inputs(r, r[:2], given, 3), inputs_along(r, r[:2], given, 3, 'shift')))
    flat, plain = r.reshape(6, 14, 14), np.arange(196).reshape(14, 14)
    own = dict(mirror=np.stack([flat, flat[:, :, ::-1]]).sum(0), updown=np.stack([flat, flat[:, ::-1]]).sum(0), turn=np.stack([flat, flat[:, ::-1, ::-1]]).sum(0), transposed=np.stack([flat, flat.transpose(0, 2, 1)]).sum(0))
    same = dict(mirror=lambda i, j: (i, 4 - j), updown=lambda i, j: (4 - i, j), turn=lambda i, j: (4 - i, 4 - j), transposed=lambda i, j: (j, i))
    for way, pic in own.items():
        W, _, _ = inputs_along(pic.reshape(6, 196), pic.reshape(6, 196), plain, 2, way)
        moved = [(i, j) for i in range(5) for j in range(5) if (turned([(p // 5, p % 5) for p in range(25)], way)[5 * i + j]).any()]
        assert len(moved) == 10 and all((W[:, :, 5 * i + j] == W[:, :, 5 * same[way](i, j)[0] + same[way](i, j)[1]]).all() for i, j in moved), way
    # renaming: on a ring the shift by one costs nothing and is found
    n = 24
    ring = np.exp(-np.minimum((d := np.abs(np.subtract.outer(np.arange(n), np.arange(n)))), n - d) / 3.) + .3 * np.cos(np.subtract.outer(np.arange(n), np.arange(n)) * np.pi / 6)
    assert cost(ring, (np.arange(n) + 1) % n) < 1e-20 and cost(ring, rng.permutation(n)) > .1
    assert min(cost(ring, rename(ring, 0, b, 0)) for b in (1, 2, 3)) < 1e-20
    maps = known_maps(np.argwhere(np.ones((14, 14))))
    whole = np.argwhere(np.ones((14, 14)))
    assert (along(whole, np.array((0, 1))) == maps['right']).all() and (along_mirror(whole, 1) == maps['left_right']).all() and (along_mirror(whole, 0) == maps['up_down']).all()
    assert [(s >= 0).sum() for s in maps.values()] == [182, 182, 182, 182, 196, 196, 196, 196] and maps['right'][15] == 16 and maps['down'][15] == 29 and maps['half_turn'][0] == 195
    # both circuits learn something, and what is shared stays shared
    y, x = np.arange(200) % 10, rng.random((200, 196))
    for k in range(200):
        x[k, y[k] * 19:y[k] * 19 + 12] += 1
    for places, version in ((None, 'fixed'), (given, 'fixed'), (given, 'free')):
        a = argparse.Namespace(version=version, gates=128, pick=8, sharp0=.8, sharp=.8)
        W, _, region = inputs(x, x[:3], places, 2)
        m, live = circuit(a, W, y, region, 80, 1)
        assert (predict(m, W) != y).mean() < .6, (version, (predict(m, W) != y).mean())
        assert version == 'free' or (m.A[:-1] == m.A[-1]).all()
    print('a field with equal neighbours is laid out exactly, energies and costs equal plain sums, turned layouts count as right, inputs equal those of images.py, circuits learn')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'layout', 'rename', 'learn', 'blocks'])
    p.add_argument('--folder')
    p.add_argument('--images', choices=['mnist', 'fashion'], default='fashion')
    p.add_argument('--places', choices=['given', 'found', 'random', 'nothing'], default='found')
    p.add_argument('--version', choices=['fixed', 'free'], default='fixed')
    p.add_argument('--along', choices=ALONG, default='shift', help='the map along which the circuit is shared, see `turned`')
    p.add_argument('--examples', type=int, default=5000)
    p.add_argument('--unlabeled', type=int, default=0, help='find the places from only so many of the images')
    p.add_argument('--starts', type=int, default=16, help='of the search for places')
    p.add_argument('--partial', action='store_true', help='rename: with partial correlations')
    p.add_argument('--bits', type=int, default=4)
    p.add_argument('--gates', type=int, default=1024)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--pick', type=int, default=16)
    p.add_argument('--sharp0', type=float, default=.8)
    p.add_argument('--sharp', type=float, default=.8)
    p.add_argument('--seed', type=int, default=1, help='of the order of the pixels, the circuit and the random places')
    a = p.parse_args()
    {'check': check, 'layout': lambda: show_layout(a), 'rename': lambda: show_rename(a), 'learn': lambda: run(a), 'blocks': lambda: blocks(a)}[a.mode]()
