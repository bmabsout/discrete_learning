"""
Do learned exceptions to a shared circuit help on small images, as they do on curves?

As discover_sharing.py, but the windows are squares moved over an image in two directions. MNIST and
Fashion-MNIST are averaged down to 14x14 and every pixel becomes a few bits, one for each threshold.
Three versions of the same learner: 'fixed' is one circuit used at every position, 'learned' starts as
that and lets gates split off at a price, 'free' has a separate circuit for every position.

Votes are added over all positions (--regions 1), which forgets where something was seen, or separately
in regions x regions parts of the image, each with its own last layer (see Shared).

--change makes images whose lower half follows other rules: 'inverted' swaps light and dark there,
'mirrored' swaps left and right, 'scrambled' lets the pixels there change places.

--compare adds input bits that compare two pixels of the 14x14 image, x_i - x_j >= t, for example
'--compare right1 down1'. Offsets: right, down, diag (down and right), anti (down and left), each with a distance.
A window only gets the pairs with both pixels inside it, so it sees no further than without them. The --compare-bits
thresholds of an offset are quantiles of its differences that are not 0, in the training images.

The 2000 tuning images are taken from the training images. The official test images are read only with --final.

  python images.py check
  python images.py learn --folder DIR --images fashion --version learned --gates 1024
  python images.py baseline --folder DIR --images fashion --model forest --setting 0.1

With the environment variable KEEP_STATE=FOLDER an unfinished run of `learn` is saved every few minutes, and the same
command continues it, with exactly the result of an uninterrupted run (see Kept).

DIR/mnist and DIR/fashion hold the four original files each (train-images-idx3-ubyte.gz and so on).
"""
import argparse
import gzip
import hashlib
import os
import pickle
import sys
import time

import numpy as np

from discover_sharing import Shared, learn, softmax
from input_bits import State
from shared_scaling import effects
from scaling import forward

TUNING = 2000
WAYS = {'right': (0, 1), 'down': (1, 0), 'diag': (1, 1), 'anti': (1, -1)}


def read(folder, name, part):
    """The original files: images (examples, 28, 28) and labels"""
    x, y = (gzip.open(os.path.join(folder, name, f'{part}-{kind}-ubyte.gz')).read() for kind in ('images-idx3', 'labels-idx1'))
    return np.frombuffer(x, np.uint8, offset=16).reshape(-1, 28, 28), np.frombuffer(y, np.uint8, offset=8).astype(np.int64)


def change(X, how):
    """X (thresholds, rows, columns, examples). Another rule for the lower half"""
    X, half = X.copy(), X.shape[1] // 2
    if how == 'inverted':
        X[:, half:] = 1 - X[::-1, half:]  # thresholds in reverse, so that they stay ordered
    if how == 'mirrored':
        X[:, half:] = X[:, half:, ::-1]
    if how == 'scrambled':  # the pixels of the lower half change places, in every image alike
        t, _, columns, examples = X.shape
        order = np.random.default_rng(1).permutation((X.shape[1] - half) * columns)
        X[:, half:] = X[:, half:].reshape(t, -1, examples)[:, order].reshape(t, -1, columns, examples)
    return X


def offset(name):
    """'down2' -> (2, 0)"""
    way, far = name.rstrip('0123456789'), int(name.lstrip('abcdefghijklmnopqrstuvwxyz'))
    return WAYS[way][0] * far, WAYS[way][1] * far


def inner(move, side):
    """Rows and columns of the pixels in a square whose partner, `move` further, is in the square as well"""
    return tuple(slice(max(0, -k), side - max(0, k)) for k in move)


def differences(small, move):
    """small (examples, 14, 14). Pixel minus partner, NaN where the partner is outside the image"""
    out, (r, c) = np.full(small.shape, np.nan), inner(move, small.shape[1])
    out[:, r, c] = small[:, r, c] - small[:, r.start + move[0]:r.stop + move[0], c.start + move[1]:c.stop + move[1]]
    return out


def moved(x, down, right, mirror):
    """Copies of the images (examples, rows, columns): mirrored left to right, then shifted. What comes in from outside is background, 0"""
    x, out, (r, c) = x[:, :, ::-1] if mirror else x, np.zeros_like(x), inner((down, right), x.shape[1])
    out[:, r.start + down:r.stop + down, c.start + right:c.stop + right] = x[:, r, c]
    return out


def compared(train, test, move, n, original=None):
    """Bits (thresholds, 14, 14, examples) for both. The thresholds come from the first, or from `original`"""
    D = [differences(z, move) for z in (train, test)]
    seen = D[0] if original is None else differences(original, move)
    seen = seen[~np.isnan(seen) & (seen != 0)]
    levels = np.quantile(seen, np.arange(1, n + 1) / (n + 1))
    return [np.stack([z >= l for l in levels]).astype(np.uint8).transpose(0, 2, 3, 1) for z in D]


def load(folder, name, examples, bits, how, final, compare=(), compare_bits=2, copy=None):
    """
    Bits (thresholds, 14, 14, examples) and labels, for learning and for judging. With `compare` (offsets)
    also two lists, for learning and for judging, with the bits of every offset. copy (down, right, mirror): instead of the
    training images copies of them, moved by whole pixels of the original 28x28 images. All thresholds are those without `copy`
    """
    x, y = read(folder, name, 'train')
    order = np.random.default_rng(0).permutation(len(x))
    use, held = order[TUNING:TUNING + examples], order[:TUNING]
    if final:
        xt, yt = read(folder, name, 't10k')
    else:
        xt, yt = x[held], y[held]
    x, y = x[use], y[use]
    small = [z.reshape(-1, 14, 2, 14, 2).mean((2, 4)) for z in (x, xt)]
    original = small[0]
    if copy:
        small[0] = moved(x, *copy).reshape(-1, 14, 2, 14, 2).mean((2, 4))
    levels = np.quantile(original[original > 0], np.arange(1, bits + 1) / (bits + 1))
    X, Xt = (change(np.stack([z > l for l in levels]).astype(np.uint8).transpose(0, 2, 3, 1), how) for z in small)
    if compare:
        both = [compared(*small, move, compare_bits, original) for move in compare]
        return X, y, Xt, yt, [b[0] for b in both], [b[1] for b in both]
    return X, y, Xt, yt


def windows(X, window, stride):
    """(inputs of a window, examples, positions), and the row and column where each window starts"""
    side = X.shape[1]
    at = [(i, j) for i in range(0, side - window + 1, stride) for j in range(0, side - window + 1, stride)]
    return np.stack([X[:, i:i + window, j:j + window].reshape(-1, X.shape[3]) for i, j in at], -1), at


def add_pairs(W, at, window, pairs, compare):
    """The bits that compare pixels, only those with both pixels in the window"""
    rows = [W]
    for D, move in zip(pairs, compare):
        r, c = inner(move, window)
        rows.append(np.stack([D[:, i + r.start:i + r.stop, j + c.start:j + c.stop].reshape(-1, D.shape[3]) for i, j in at], -1))
    return np.concatenate(rows)


def add_place(W, at):
    """Inputs that tell a circuit where its window is: one for every row and column limit"""
    tell = np.array([[v[k] >= limit for v in at] for k in (0, 1) for limit in sorted({v[k] for v in at})[1:]], np.uint8)
    return np.concatenate([W, np.repeat(tell[:, None], W.shape[1], 1)])


def regions(at, n):
    """Number of the region for each window, n x n regions"""
    rows = sorted({i for i, _ in at})
    place = {v: k * n // len(rows) for k, v in enumerate(rows)}
    return np.array([place[i] * n + place[j] for i, j in at])


class Kept(State):
    """
    State of input_bits.py for a Shared circuit: all gates, who follows the pattern, and the random numbers.
    also: a list that the run fills on the way, kept as well
    """

    def __init__(self, path, every=240., also=None):
        super().__init__(path, every)
        self.also = [] if also is None else also

    def save(self, step, m, rng):
        if time.perf_counter() - self.last < self.every:
            return
        with open(self.path + '.new', 'wb') as f:
            pickle.dump((step, m.A, m.B, m.T, m.who, m.may, m.kept, rng.bit_generator.state, self.seconds(), self.also), f)
        os.replace(self.path + '.new', self.path)
        self.last = time.perf_counter()

    def load(self, m, rng):
        if not os.path.exists(self.path):
            return 0
        with open(self.path, 'rb') as f:
            step, m.A[:], m.B[:], m.T[:], m.who[:], m.may[:], m.kept, rng.bit_generator.state, self.before, *also = pickle.load(f)
        self.also[:] = also[0] if also else []  # files from before `also` have none
        print('continues at step', step, file=sys.stderr, flush=True)
        return step


def predict(m, X):
    """Classes for X (inputs, examples, positions), in parts to save memory"""
    c, out = m.c, []
    for part in np.array_split(np.arange(X.shape[1]), max(1, X.shape[1] // 512)):
        V, S = np.zeros((c.at[-1], len(part)), np.uint8), np.zeros((m.P, c.J, len(part)), np.int16)
        for p in range(m.P):
            V[:c.d] = X[:, part, p]
            forward(c.d, c.at, m.A[p], m.B[p], m.T[p], V, c.votes, S[p])
        out.append(m.count(S).argmax(0))
    return np.concatenate(out)


def split(m, live):
    """Share of the gates at work that left the common pattern, in percent: per position, and per layer and position"""
    use, off = live[:, m.c.d:], live[:, m.c.d:] & (m.who < 0)
    cut = m.c.at[1:] - m.c.d
    each = [100 * off[:, a:b].sum(1) / np.maximum(1, use[:, a:b].sum(1)) for a, b in zip(cut[:-1], cut[1:])]
    return 100 * off.sum(1) / use.sum(1), np.array(each)


def baseline(a, x, y, xt, seed):
    """Predicted classes of an ordinary model on the same bits. x (examples, bits)"""
    s = a.setting
    if a.model == 'cnn':
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        width, decay, epochs = int(s[0]), s[1], int(s[2])
        x, xt = (torch.tensor(z, dtype=torch.float32).reshape(len(z), a.bits, 14, 14) for z in (x, xt))
        y, n = torch.tensor(y), torch.nn
        net = n.Sequential(n.Conv2d(a.bits, width, 3, 1, 1), n.ReLU(), n.MaxPool2d(2), n.Conv2d(width, 2 * width, 3, 1, 1), n.ReLU(), n.MaxPool2d(2),
                           n.Flatten(), n.Dropout(.3), n.Linear(2 * width * 9, 10))
        o = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=decay)
        for e in range(epochs):
            for g in o.param_groups:
                g['lr'] = 3e-3 * (1 - e / epochs)
            for i in torch.randperm(len(x)).split(100):
                o.zero_grad()
                n.functional.cross_entropy(net(x[i]), y[i]).backward()
                o.step()
        net.eval()
        with torch.no_grad():
            return net(xt).argmax(1).numpy()
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    if a.model == 'linear':
        m = LogisticRegression(C=s[0], max_iter=500)
    elif a.model == 'forest':
        m = RandomForestClassifier(500, max_features=s[0], random_state=seed)
    else:
        m = MLPClassifier((int(s[0]),), alpha=s[1], max_iter=60, early_stopping=False, random_state=seed)
    return m.fit(x, y).predict(xt)


def check_pairs(rng):
    """Every bit that compares two pixels of a window, against the images themselves"""
    a, b, side, n, moves = rng.integers(0, 9, (40, 14, 14)) / 4, rng.integers(0, 9, (7, 14, 14)) / 4, 6, 3, [offset(f'{w}{k}') for w in WAYS for k in (1, 2)]
    assert moves == [(0, 1), (0, 2), (1, 0), (2, 0), (1, 1), (2, 2), (1, -1), (2, -2)]
    both = [compared(a, b, move, n) for move in moves]
    for z, which in ((a, 0), (b, 1)):
        W, at = windows(np.zeros((1, 14, 14, len(z)), np.uint8), side, 4)
        W, row = add_pairs(W, at, side, [x[which] for x in both], moves), side ** 2
        for di, dj in moves:
            # thresholds and pairs written out, and only from the first images
            inside = lambda i, j, size: 0 <= i < size and 0 <= j < size
            seen = [e[i, j] - e[i + di, j + dj] for e in a for i in range(14) for j in range(14) if inside(i + di, j + dj, 14)]
            levels = np.quantile([v for v in seen if v], [(k + 1) / (n + 1) for k in range(n)])
            for t in levels:
                for i in range(side):
                    for j in range(side):
                        if inside(i + di, j + dj, side):
                            assert all((W[row, :, p] == (z[:, r + i, c + j] - z[:, r + i + di, c + j + dj] >= t)).all() for p, (r, c) in enumerate(at))
                            row += 1
        assert row == len(W)
    print(f'all {row - side ** 2} bits of a window that compare pixels equal a direct evaluation, at {len(at)} positions')


def check():
    """
    Windows, regions, and with separate votes for each region: signals, counts, loss and effects of flips. Every
    position holds only the votes of its own region; signals, votes and effects are the same as with all of them
    """
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, (2, 14, 14, 3)).astype(np.uint8)
    W, at = windows(X, 6, 4)
    assert W.shape == (72, 3, 9) and all(W[1 * 36 + 2 * 6 + 3, e, p] == X[1, i + 2, j + 3, e] for p, (i, j) in enumerate(at) for e in range(3))
    Z = change(X, 'scrambled')
    assert (Z[:, :7] == X[:, :7]).all() and (Z != X).any() and (Z.sum((1, 2)) == X.sum((1, 2))).all()
    assert (regions(at, 3) == np.arange(9)).all() and (regions(at, 1) == 0).all() and (change(change(X, 'inverted'), 'inverted') == X).all()
    check_pairs(np.random.default_rng(1))
    E, P, J, d, region, tried = 30, 5, 3, 8, np.array([0, 1, 1, 2, 0]), 0
    X, y = rng.integers(0, 2, (d, E, P)).astype(np.uint8), rng.integers(0, J, E)
    m = Shared(d, J, 9, 3, P, rng, region=region)
    votes, last = m.c.votes, m.c.at[-2]

    def loss(scale, new=None):
        """Slowly, from scratch; new = (position, gate, output)"""
        Z = np.zeros((J, E))
        for p in range(P):
            V = list(X[:, :, p].astype(int))
            for g, (a, b, t) in enumerate(zip(m.A[p], m.B[p], m.T[p])):
                V.append(np.full(E, new[2]) if new and new[:2] == (p, g) else t >> (V[a] + 2 * V[b]) & 1)
            for j in range(J):
                k = last + (region[p] * J + j) * votes
                Z[j] += (2 * np.array(V[k:k + votes]) - 1).sum(0)
        L = Z * scale
        return Z, np.log(np.exp(L).sum(0)) - L[y, np.arange(E)]

    def watch(step, live):
        nonlocal tried
        prob, scale = np.zeros((J, E), np.float32), np.float32(.3)
        Z = m.rerun(live)
        assert (Z == loss(1.)[0]).all() and abs(softmax(Z, y, scale, prob) - loss(scale)[1].sum()) < 1e-3
        if step % 20:
            return
        top, all_, q = m.c.at[-1], np.tile(prob, (3, 1)), np.zeros((m.c.K, E), np.float32)
        assert m.V.shape[1] == top - 2 * J * votes and m.S.shape[1] == J
        for p in range(P):
            V, Z = np.zeros((top, E), np.uint8), np.zeros((3 * J, E), np.int16)  # with the votes of all regions
            V[:d] = X[:, :, p]
            forward(d, m.c.at, m.A[p], m.B[p], m.T[p], V, votes, Z)
            assert (m.own(V, p, d) == m.V[p]).all() and (Z[region[p] * J:][:J] == m.S[p]).all()
            effects(d, m.c.at, m.A[p], m.B[p], m.T[p], V, live[p], live[p], votes, 1, all_, y + J * region[p], scale, np.zeros((8, top, E), np.uint8),
                    np.zeros((8, top), np.uint8), np.zeros((8, top), np.int64), np.zeros((8, 3 * J, E), np.int16), q)
            for g in np.flatnonzero(live[p, d:]):
                assert np.abs(loss(scale, (p, g, 0))[1] - loss(scale, (p, g, 1))[1] - q[g]).max() < 1e-3
                tried += 1
            some = np.flatnonzero(live[p, d:])[::2]  # as in learn: half of the gates, with rows only for these
            todo, row, few = np.zeros(top, bool), np.zeros(m.c.K, int), np.zeros((len(some), E), np.float32)
            todo[d + some], row[some], own = True, np.arange(len(some)), len(m.V[p])
            effects(d, m.at, *m.gates(p), m.V[p], m.own(live[p], p, d), m.own(todo, p, d), votes, 1, prob, y, scale, np.zeros((8, own, E), np.uint8),
                    np.zeros((8, own), np.uint8), np.zeros((8, own), np.int64), np.zeros((8, J, E), np.int16), few, m.own(row, p))
            assert (few == q[some]).all()
    learn(m, X, y, rng, 100, 3, 20, price=.3, together=True, watch=watch)
    assert (predict(m, X) == m.run(X).argmax(0)).all()
    print(f'windows are right; with votes per region 100 steps give right counts and losses, {tried} gates flipped for all cases right effects, the same with the votes of all regions')


def grid(v):
    n = int(len(v) ** .5)
    return ' , '.join(' '.join(f'{x:.0f}' for x in row) for row in np.reshape(v, (n, n)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn', 'baseline'])
    p.add_argument('--folder', help='where the image files are')
    p.add_argument('--images', choices=['mnist', 'fashion'], default='fashion')
    p.add_argument('--change', choices=['none', 'inverted', 'mirrored', 'scrambled'], default='none')
    p.add_argument('--final', action='store_true', help='judge on the official test images instead of the tuning images')
    p.add_argument('--examples', type=int, default=5000)
    p.add_argument('--bits', type=int, default=2, help='thresholds per pixel')
    p.add_argument('--compare', nargs='*', default=[], help='also bits that compare two pixels, e.g. right1 down1 diag1 anti1 right2')
    p.add_argument('--compare-bits', type=int, default=2, help='thresholds for each offset')
    p.add_argument('--window', type=int, default=6)
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--regions', type=int, default=1, help='votes are kept apart in n x n parts of the image')
    p.add_argument('--place', action='store_true', help='control: a circuit also reads where its window is')
    p.add_argument('--version', choices=['fixed', 'learned', 'free'], default='learned')
    p.add_argument('--price', type=float, default=.3, help='of a gate that splits off, for the learned version')
    p.add_argument('--gates', type=int, default=512, help='per position')
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--pick', type=int, default=8)
    p.add_argument('--sharp0', type=float, default=.03, help='how sharply votes count at the start; as --sharp: no schedule')
    p.add_argument('--sharp', type=float, default=1.)
    p.add_argument('--single', action='store_true', help='if the changes of a step fail together, try them one after the other')
    p.add_argument('--model', choices=['linear', 'forest', 'mlp', 'cnn'])
    p.add_argument('--setting', type=float, nargs='*')
    p.add_argument('--save', help='folder for the learned circuits')
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    if a.mode == 'check':
        check()
        raise SystemExit
    moves = [offset(name) for name in a.compare]
    if moves and (a.change != 'none' or a.mode == 'baseline'):
        p.error('--compare works on unchanged images and with learn only')
    X, y, Xt, yt, *pairs = load(a.folder, a.images, a.examples, a.bits, a.change, a.final, moves, a.compare_bits)
    start, where = time.perf_counter(), 'test' if a.final else 'tuning'
    if a.mode == 'baseline':
        z = baseline(a, X.reshape(-1, len(y)).T, y, Xt.reshape(-1, len(yt)).T, a.seed)
        print(f'{where} {100 * (z != yt).mean():.2f}% | {time.perf_counter() - start:.0f} s')
        raise SystemExit
    (W, at), (Wt, _) = windows(X, a.window, a.stride), windows(Xt, a.window, a.stride)
    if moves:
        W, Wt = add_pairs(W, at, a.window, pairs[0], moves), add_pairs(Wt, at, a.window, pairs[1], moves)
    if a.place:
        W, Wt = add_place(W, at), add_place(Wt, at)
    price, together = {'fixed': (1000., True), 'learned': (a.price, True), 'free': (0., False)}[a.version]
    rng, P = np.random.default_rng(a.seed), len(at)
    m = Shared(len(W), 10, a.gates // a.depth, a.depth, P, rng, region=regions(at, a.regions))
    m.free, state = True, None
    if os.environ.get('KEEP_STATE'):
        os.makedirs(os.environ['KEEP_STATE'], exist_ok=True)
        state = Kept(os.path.join(os.environ['KEEP_STATE'], hashlib.sha256(repr(sorted(vars(a).items())).encode()).hexdigest()[:16]))
    live = learn(m, W, y, rng, a.steps, a.pick, price=price, sharp0=a.sharp0, sharp=a.sharp, together=together, single=a.single, state=state)
    took = state.seconds() if state else time.perf_counter() - start
    train, test = (100 * (predict(m, x) != z).mean() for x, z in ((W, y), (Wt, yt)))
    idle = ' '.join(f'{100 * np.mean([k == 0 for k in part]):.0f}' for part in np.array_split(m.kept, 5))
    use, (off, layers) = live[:, m.c.d:], split(m, live)
    alone = use & (m.who < 0)
    if a.save:
        os.makedirs(a.save, exist_ok=True)
        name = '_'.join(str(v) for v in (a.images, a.change, a.version, a.price, a.gates, a.regions, a.bits, a.window, a.stride, a.examples, a.steps, a.seed, where, *a.compare, *([a.compare_bits] if moves else [])))
        np.savez_compressed(os.path.join(a.save, name), A=m.A, B=m.B, T=m.T, who=m.who, live=live, at=np.array(at), layers=m.c.at)
    print(f'{where} {test:.2f}% train {train:.2f}% | split off {100 * alone.sum() / use.sum():.2f}% | at work per position {use.sum(1).mean():.0f}, different gates {(use & (m.who == 0)).any(0).sum() + alone.sum()}'
          f' | split per position {grid(off)} | per layer {" ".join(f"{x:.1f}" for x in layers.mean(1))} | {P} positions | {f"{len(W)} bits per window | " if moves else ""}steps without a change {idle}% | {took:.0f} s')
    if state:
        state.done()
