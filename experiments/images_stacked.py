"""
Do several shared layers with growing windows help on images, as they do in convolutional networks?

The circuits of stacked.py in two dimensions: a shared gate has one copy at every place of a grid, and all copies read the
same two bits relative to their own place. A layer is written width:window:stride; window and stride refer to the grid
of the layer before. A gate may also read earlier layers and the inputs, as far as its copy could see them through the
layers between. There is no padding: a window never leaves the grid, so grids shrink (14 -> 12 -> 6 ...).

The last layer votes for the classes at every place of the last grid, with its own gates in each of regions x regions
parts of the image, as in images.py. A 6:2 window and two 1:1 layers are the circuit of `images.py --version fixed --depth 4`.
Inputs are the bits of images.py: thresholds of a pixel, and comparisons of two pixels that are both in the window.

--copies adds copies of the training images: 'mirror' left to right, 'shift' by one pixel of the 28x28 images in each of
the four directions, both: every shift also mirrored (2, 5 or 10 times the images). Use it with --batch, or a step takes all of
them and memory grows alike. Thresholds and the training error are those of the original images.

  python images_stacked.py check
  python images_stacked.py learn --folder DIR --images fashion --layers 128:3:1 128:1:1 128:2:2 128:1:1 128:3:1 128:1:1 --seconds 300
"""
import argparse
import gzip
import os
import tempfile
import time

import numpy as np
from numba import get_num_threads, njit

from discover_sharing import TABLES, swap
from images import WAYS, add_pairs, load, moved, offset, regions, windows
from scaling import forward, gate, liveness, readers
from shared_scaling import softmax
from stacked import Stack, changes, effects, joint, options, progress, quadrants, shifted


@njit(cache=True, fastmath=True)
def refresh(first, d, at, A, B, T, V, fresh):
    """forward for the signals marked in `fresh` and all above that read one of them, directly or not"""
    for k in range(at[first], at[-1]):
        if not fresh[k] and (fresh[A[k - d]] or fresh[B[k - d]]):
            fresh[k] = 1
        if fresh[k]:
            gate(T[k - d], V[A[k - d]], V[B[k - d]], V[k])
    fresh[:] = 0


class Grid(Stack):
    """
    Signals: layer by layer, channel by channel, place by place (row by row). moves: for every input channel the offset of
    the second pixel it compares, (0, 0) for thresholds. A wire is (layer, channel, row offset * window + column offset)
    """
    def __init__(self, moves, side, layers, votes, J, rng, parts=1):
        layers = [*layers, (votes * J, 1, 1)]
        self.J, self.rng, self.L, self.parts = J, rng, len(layers), parts
        self.width, self.side = [len(moves)] + [w for w, _, _ in layers], [side]
        self.R, self.W = {}, {}  # a copy at (i, j) of layer l may read rows i * R to i * R + W - 1 of layer s, columns alike
        for l, (_, k, stride) in enumerate(layers, 1):
            self.side.append((self.side[-1] - k) // stride + 1)
            assert self.side[-1] > 0, 'the windows leave no place'
            self.R[l, l - 1], self.W[l, l - 1] = stride, k
            for s in range(l - 2, -1, -1):
                self.R[l, s], self.W[l, s] = stride * self.R[l - 1, s], self.W[l - 1, s] + (k - 1) * self.R[l - 1, s]
        self.P = [n * n for n in self.side]
        self.at = np.concatenate([[0], np.cumsum(np.array(self.width) * self.P)])
        self.d, self.votes = int(self.at[1]), votes * self.P[-1]
        n = self.side[-1]
        self.region = regions([(i, j) for i in range(n) for j in range(n)], parts)
        self.layer = np.repeat(np.arange(1, self.L + 1), [*self.width[1:-1], self.width[-1] * parts ** 2])
        self.first = np.concatenate([[0, 0], np.cumsum(self.width[1:])])
        self.places = [self.spots(g) for g in range(len(self.layer))]
        self.of = np.zeros(self.at[-1] - self.d, np.int64)  # the shared gate of every copy
        for g in range(len(self.layer)):
            self.of[self.copies(g) - self.d] = g
        self.pixels = {}  # input wires for layer l: both pixels of a comparison are in what the copy can see
        for l in range(1, self.L + 1):
            w = self.W[l, 0]
            self.pixels[l] = np.array([(c, i * w + j) for c, (a, b) in enumerate(moves) for i in range(w) for j in range(w) if 0 <= i + a < w and 0 <= j + b < w])
        self.src, self.T = np.zeros((len(self.layer), 2, 3), np.int64), rng.integers(1, 15, len(self.layer))

    def spots(self, g):
        """Where gate g has copies: everywhere, a voting gate only in its region"""
        l = self.layer[g]
        return np.arange(self.P[l]) if l < self.L else np.flatnonzero(self.region == (g - self.first[l]) // self.width[l])

    def draw(self, l, n, inputs):
        out = super().draw(l, n, inputs)
        r, s = self.rng, out[:, 0]
        out[:, 2] = r.integers(0, np.array([self.W[l, x] ** 2 for x in range(l)])[s])
        k = np.flatnonzero(s == 0)
        out[k, 1:] = self.pixels[l][r.integers(0, len(self.pixels[l]), len(k))]
        return out

    def rows(self, g, wires):
        """The signals that the copies of gate g read: (wires, copies)"""
        l, (s, c, o) = self.layer[g], wires.T
        n, R, w = (np.array([v(x) for x in range(l)])[s][:, None] for v in (lambda x: self.side[x], lambda x: self.R[l, x], lambda x: self.W[l, x]))
        i, j = np.divmod(self.places[g], self.side[l])
        return self.at[s][:, None] + c[:, None] * n * n + (i * R + o[:, None] // w) * n + j * R + o[:, None] % w

    def copies(self, g):
        l = self.layer[g]
        return self.at[l] + (g - self.first[l]) % self.width[l] * self.P[l] + self.places[g]

    def unroll(self):
        A, B = np.zeros((2, self.at[-1] - self.d), np.int64)
        for g in range(len(self.T)):
            A[self.copies(g) - self.d], B[self.copies(g) - self.d] = self.rows(g, self.src[g])
        return A, B, self.T[self.of]

    def run(self, X, part=500):
        """Counts for the bits X (channels, examples, places)"""
        out, code = [], self.unroll()
        for e in range(0, X.shape[1], part):
            Z = X[:, e:e + part]
            V, S = np.zeros((self.at[-1], Z.shape[1]), np.uint8), np.zeros((self.J, Z.shape[1]), np.int16)
            V[:self.d] = Z.transpose(0, 2, 1).reshape(self.d, -1)
            forward(self.d, self.at, *code, V, self.votes, S)
            out.append(S.astype(np.int64))
        return np.concatenate(out, 1)


class Packed:
    """Bits (channels, examples, places), eight in a byte. [:, some] gives those of some examples"""
    def __init__(self, parts):
        parts = [(np.packbits(x, axis=2), x.shape[2]) for x in parts]
        self.B, self.places = np.concatenate([b for b, _ in parts], 1), parts[0][1]
        self.shape = (*self.B.shape[:2], self.places)

    def __getitem__(self, some):
        return np.unpackbits(self.B[some], axis=2, count=self.places)


def learn(m, X, y, steps, pick=8, wires=128, inputs=.3, sharp0=.4, sharp=.4, tries=10, seconds=0, batch=0, watch=None, hold=1):
    """
    X (channels, examples, places). As stacked.learn with way='first': one gate after the other gets a fresh exact estimate, and the
    first of its `tries` best changes that lowers the real loss stays. batch: a step sees that many examples,
    in turn, and the next ones follow after `hold` steps
    """
    rng, d, at, n = m.rng, m.d, m.at, get_num_threads()
    E = min(batch or X.shape[1], X.shape[1])
    V, S, live = np.zeros((at[-1], E), np.uint8), np.zeros((m.J, E), np.int16), np.zeros(at[-1], bool)
    D, moved, queue, shift = np.zeros((n, at[-1], E), np.uint8), np.zeros((n, at[-1]), np.uint8), np.zeros((n, at[-1]), np.int64), np.zeros((n, m.J, E), np.int16)
    prob, sh, fresh = np.zeros((m.J, E), np.float32), np.zeros((m.J, E), np.int16), np.zeros(at[-1], np.uint8)
    for g, l in enumerate(m.layer):
        m.src[g] = m.draw(l, 2, inputs)
    A, B, T = m.unroll()
    order, now, z, m.kept = np.zeros(0, np.int64), 0, y, []

    def put(g):
        c = m.copies(g) - d
        (A[c], B[c]), T[c] = m.rows(g, m.src[g]), m.T[g]
        fresh[c + d] = 1

    def at_work():
        liveness(d, at, A, B, T, live)
        used = np.zeros(len(m.T), bool)
        used[m.of[live[d:]]] = True
        return used
    for step, f in progress(steps, seconds):
        scale = np.float32(sharp0 * (sharp / sharp0) ** min(1., f / .8) / m.votes ** .5)
        used = at_work()
        for g in np.flatnonzero(~used):  # free trial structure
            m.src[g], m.T[g] = m.draw(m.layer[g], 2, inputs), rng.integers(1, 15)
            put(g)
        if step == 0 or E < len(y) and step % hold == 0:
            if now + E > len(order):
                order, now = rng.permutation(len(y)) if E < len(y) else np.arange(len(y)), 0
            some, now = order[now:now + E], now + E
            V[:d], z = X[:, some].transpose(0, 2, 1).reshape(d, E), y[some]
            forward(d, at, A, B, T, V, m.votes, S)
            fresh[:] = 0
        else:  # the redrawn gates have no reader at work: the votes stay as they are
            refresh(1, d, at, A, B, T, V, fresh)
        loss, kept = softmax(S.astype(np.int64), z, scale, prob), 0
        if watch:
            watch(step, V, S, live, z, scale)
        start, who = readers(d, A, B, T, live, len(V))
        for g in rng.choice(np.flatnonzero(used), min(pick, used.sum()), replace=False):
            l, c = m.layer[g], m.copies(g)
            if not live[c].any():
                continue
            q, C = np.zeros((len(c), E), np.float32), np.zeros((len(c), E), np.uint8)
            effects(c, d, at, A, B, T, V, live, m.votes, prob, z, scale, D, moved, queue, shift, q)
            side = rng.integers(2)
            cand = np.concatenate([m.src[g, side][None], m.draw(l, wires, inputs)])
            rows, other, told = m.rows(g, cand), m.rows(g, m.src[g, 1 - side][None])[0], m.T[g] if side == 0 else swap(m.T[g])
            est = quadrants(V, rows, other, q) @ TABLES
            est -= est[0, told]
            for i, t in options('first', tries, est, None):
                changes(V, rows[i], other, t, c, C)
                joint(d, at, A, B, T, V, live, start, who, c, C, m.votes, D[0], moved[0], queue[0], sh)
                if shifted(S, sh, z, scale) <= loss + 1e-3:
                    m.src[g, side], m.T[g] = cand[i], t if side == 0 else swap(t)
                    put(g)
                    refresh(l, d, at, A, B, T, V, fresh)
                    S += sh
                    loss = softmax(S.astype(np.int64), z, scale, prob)
                    liveness(d, at, A, B, T, live)
                    start, who = readers(d, A, B, T, live, len(V))
                    kept += 1
                    break
        m.kept.append(kept)
    return at_work()


def bits(X, pairs, moves, compare_bits):
    """Input channels (channels, examples, places) and the offset each one compares"""
    X = np.concatenate([X, *pairs])
    return np.ascontiguousarray(X.reshape(len(X), -1, X.shape[3]).transpose(0, 2, 1)), [(0, 0)] * (len(X) - compare_bits * len(moves)) + [v for v in moves for _ in range(compare_bits)]


def versions(copies):
    """(down, right, mirror) for the training images and the copies that --copies names, the original first"""
    shifts = [(0, 0), *([(0, 1), (0, -1), (1, 0), (-1, 0)] if 'shift' in copies else [])]
    return [(*s, m) for m in ([False, True] if 'mirror' in copies else [False]) for s in shifts]


def check_copies(rng):
    x = rng.integers(0, 256, (70, 28, 28)).astype(np.uint8)
    x[rng.random(x.shape) < .3] = 0
    assert (moved(x, 0, 0, False) == x).all() and (moved(moved(x, 0, 0, True), 0, 0, True) == x).all()
    for down, right, mirror in [*versions(['shift', 'mirror']), (3, -2, True)]:  # pixel by pixel
        z = moved(x, down, right, mirror)
        for i in range(28):
            for j in range(28):
                a, b = i - down, j - right
                inside = 0 <= a < 28 and 0 <= b < 28
                assert (z[:, i, j] == (x[:, a, 27 - b if mirror else b] if inside else 0)).all()
    assert [len(set(versions(c))) for c in ([], ['mirror'], ['shift'], ['shift', 'mirror'])] == [1, 2, 5, 10] and versions(['shift', 'mirror'])[0] == (0, 0, False)

    # the bits: a copy that is not moved is the original; mirrored, and shifted by a whole pixel of the 14x14 image, they move along
    pairs = [offset('right1'), offset('down1')]
    x = rng.integers(0, 256, (2100, 28, 28)).astype(np.uint8)
    with tempfile.TemporaryDirectory() as folder:
        os.mkdir(os.path.join(folder, 'fashion'))
        for kind, head, z in (('images-idx3', 16, x), ('labels-idx1', 8, rng.integers(0, 10, len(x)).astype(np.uint8))):
            with gzip.open(os.path.join(folder, 'fashion', f'train-{kind}-ubyte.gz'), 'wb') as f:
                f.write(bytes(head) + z.tobytes())
        plain, same, mirrored, down = (load(folder, 'fashion', 100, 4, 'none', False, pairs, 2, copy) for copy in (None, (0, 0, False), (0, 0, True), (2, 0, False)))
    for a in (same, mirrored, down):  # labels and tuning images stay in any case
        assert (a[1] == plain[1]).all() and (a[2] == plain[2]).all() and (a[3] == plain[3]).all() and all((u == v).all() for u, v in zip(a[5], plain[5]))
    assert (same[0] == plain[0]).all() and all((u == v).all() for u, v in zip(same[4], plain[4]))
    assert (mirrored[0] == plain[0][:, :, ::-1]).all() and (mirrored[4][1] == plain[4][1][:, :, ::-1]).all() and (mirrored[4][0] != plain[4][0]).any()
    assert (down[0][:, 1:] == plain[0][:, :-1]).all() and not down[0][:, 0].any() and all((u[:, 1:-1] == v[:, :-2]).all() for u, v in zip(down[4], plain[4]))

    X, y = rng.integers(0, 2, (3, 50, 81)).astype(np.uint8), rng.integers(0, 3, 50)
    P, some = Packed([X[:, :20], X[:, 20:]]), rng.permutation(50)[:30]
    assert P.shape == X.shape and (P[:, some] == X[:, some]).all() and (P[:, 7:33] == X[:, 7:33]).all()
    code = []
    for Z in (X, P):
        m = Grid([(0, 0), (0, 1), (1, -1)], 9, [(6, 3, 1), (4, 2, 2)], 2, 3, np.random.default_rng(1), 2)
        learn(m, Z, y, 60, 3, 20, batch=30, hold=4)
        code.append((m.src, m.T, m.run(Z)))
    assert all((u == v).all() for u, v in zip(*code))
    print('copies: shifted by 0 equal to the original, images and bits; shifted and mirrored right pixel by pixel; tuning images and thresholds unchanged; the same circuit from packed bits')


def check():
    rng = np.random.default_rng(0)
    check_copies(np.random.default_rng(1))
    # what a gate of the first layer can read is what a window of images.py holds, bit by bit
    pairs = [offset(f'{w}{k}') for w in WAYS for k in (1, 2)]
    X, Z = rng.integers(0, 2, (3, 14, 14, 40)).astype(np.uint8), [rng.integers(0, 2, (2, 14, 14, 40)).astype(np.uint8) for _ in pairs]
    W, at = windows(X, 6, 2)
    W, (I, moves) = add_pairs(W, at, 6, Z, pairs), bits(X, Z, pairs, 2)
    m = Grid(moves, 14, [(5, 6, 2), (4, 1, 1)], 2, 3, rng, 2)
    V = I.transpose(0, 2, 1).reshape(m.d, 40)
    wires = np.concatenate([np.zeros((len(m.pixels[1]), 1), int), m.pixels[1]], 1)
    assert len(wires) == len(W) and (V[m.rows(0, wires)].transpose(0, 2, 1) == W).all() and (m.region == regions(at, 2)).all()
    print(f'the {len(W)} input bits of a 6x6 window are those of images.py, at {len(at)} places')

    for layers, parts in (([(6, 3, 1), (5, 1, 1), (6, 2, 2), (4, 2, 1)], 2), ([(5, 3, 2), (6, 2, 1), (4, 1, 1)], 3)):
        J, votes, E, side = 3, 2, 30, 9
        moves = [(0, 0), (0, 1), (1, -1)]
        m = Grid(moves, side, layers, votes, J, rng, parts)
        X, y = rng.integers(0, 2, (3, E, side * side)).astype(np.uint8), rng.integers(0, J, E)
        for g, l in enumerate(m.layer):
            m.src[g] = m.draw(l, 2, .3)

        def direct(e, forced=None):
            """The counts of one example straight from the definition; one copy (layer, channel, row, column) can be forced"""
            out, Z, n = [X[:, e].reshape(3, side, side)], np.zeros(J, int), m.side[-1]
            for l, (w, _, _) in enumerate([*layers, (votes * J, 1, 1)], 1):
                v = np.zeros((w, m.side[l], m.side[l]), int)
                for c in range(w):
                    for i in range(m.side[l]):
                        for j in range(m.side[l]):
                            g = sum(k[0] for k in layers[:l - 1]) + c
                            if l == m.L:
                                g += w * ((i * parts // n) * parts + j * parts // n)
                            a, b = (out[s][k, i * m.R[l, s] + o // m.W[l, s], j * m.R[l, s] + o % m.W[l, s]] for s, k, o in m.src[g])
                            v[c, i, j] = m.T[g] >> (a + 2 * b) & 1
                            if forced and forced[:4] == (l, c, i, j):
                                v[c, i, j] = forced[4]
                            if l == m.L:
                                Z[c // votes] += 2 * v[c, i, j] - 1
                out.append(v)
            return Z
        assert all((m.run(X)[:, e] == direct(e)).all() for e in range(E))
        # reach: what a copy may read is what it could see step by step, and never beyond the edge
        for l in range(1, m.L + 1):
            for i in range(m.side[l]):
                reach = {i}
                for s in range(l - 1, -1, -1):
                    reach = {q * m.R[s + 1, s] + o for q in reach for o in range(m.W[s + 1, s])}
                    span = set(range(i * m.R[l, s], i * m.R[l, s] + m.W[l, s]))
                    assert reach <= span <= set(range(m.side[s]))
            for c, o in m.pixels[l]:  # neither does the second pixel of a comparison
                r, k = divmod(o, m.W[l, 0])
                assert 0 <= r + moves[c][0] < m.W[l, 0] and 0 <= k + moves[c][1] < m.W[l, 0]
        assert sorted(np.concatenate([m.copies(g) for g in range(len(m.T))])) == list(range(m.d, m.at[-1]))

        A, B, T = m.unroll()
        N, n, scale = m.at[-1], get_num_threads(), np.float32(.4)
        V, S, live = np.zeros((N, E), np.uint8), np.zeros((J, E), np.int16), np.zeros(N, bool)
        V[:m.d] = X.transpose(0, 2, 1).reshape(m.d, E)
        forward(m.d, m.at, A, B, T, V, m.votes, S)
        liveness(m.d, m.at, A, B, T, live)
        prob = np.zeros((J, E), np.float32)
        softmax(S.astype(np.int64), y, scale, prob)
        loss = lambda z, e: np.log(np.exp(scale * z).sum()) - scale * z[y[e]]
        start, who = readers(m.d, A, B, T, live, N)
        flips = scores = joints = 0
        for g in range(len(m.T)):
            l, c = m.layer[g], m.copies(g)
            q = np.zeros((len(c), E), np.float32)
            effects(c, m.d, m.at, A, B, T, V, live, m.votes, prob, y, scale, np.zeros((n, N, E), np.uint8), np.zeros((n, N), np.uint8), np.zeros((n, N), np.int64), np.zeros((n, J, E), np.int16), q)
            for p, k in enumerate(m.places[g]):
                for e in range(0, E, 11):
                    spot = (l, (g - m.first[l]) % m.width[l], k // m.side[l], k % m.side[l])
                    true = loss(direct(e, (*spot, 0)), e) - loss(direct(e, (*spot, 1)), e)
                    assert abs(q[p, e] - true) < 1e-4, (g, p, e, q[p, e], true)
                    flips += abs(true) > 1e-6
            cand, other = m.draw(l, 5, .3), m.rows(g, m.src[g, 1][None])[0]
            Q = quadrants(V, m.rows(g, cand), other, q) @ TABLES
            for i, wire in enumerate(cand):  # the score of a table is the evidence of all copies where it puts out 1
                old, m.src[g, 0] = m.src[g, 0].copy(), wire
                a, b = V[m.rows(g, m.src[g])]
                m.src[g, 0] = old
                for table in (1, 6, 11):
                    assert abs(Q[i, table] - q[(table >> (a + 2 * b) & 1) == 1].sum()) < 1e-3
                    scores += 1
            table, C, sh = int(rng.integers(16)), np.zeros((len(c), E), np.uint8), np.zeros((J, E), np.int16)
            changes(V, m.rows(g, cand[:1])[0], other, table, c, C)
            joint(m.d, m.at, A, B, T, V, live, start, who, c, C, m.votes, np.zeros((N, E), np.uint8), np.zeros(N, np.uint8), np.zeros(N, np.int64), sh)
            old, m.src[g, 0], m.T[g] = (m.src[g].copy(), m.T[g]), cand[0], table
            assert (m.run(X) - S == sh).all()
            (m.src[g], m.T[g]), joints = old, joints + (sh != 0).any()
        print(f'grids {m.side}, {parts}x{parts} regions: the circuit equals the definition, no copy reads beyond the edge, effects of {flips} flips that matter, '
              f'{scores} scores of new wires and {joints} changes of all copies that matter are right')

        def watch(step, V, S, live, z, scale):  # what is kept up to date equals a fresh evaluation
            Z, F, now = np.zeros_like(V), np.zeros_like(S), np.zeros_like(live)
            Z[:m.d] = V[:m.d]
            code = m.unroll()
            forward(m.d, m.at, *code, Z, m.votes, F)
            liveness(m.d, m.at, *code, now)
            assert (Z == V).all() and (F == S).all()
        for batch, hold in ((0, 1), (20, 1), (20, 7)):
            learn(m, X, y, 150, 3, 20, batch=batch, watch=watch, hold=hold)
        learn(m, X, y, 300, 3, 20)
        print(f'  after every step signals and votes equal a fresh evaluation; learning: {100 * (m.run(X).argmax(0) != y).mean():.0f}% wrong on {E} random examples')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'learn'])
    p.add_argument('--folder', help='where the image files are, see images.py')
    p.add_argument('--images', choices=['mnist', 'fashion'], default='fashion')
    p.add_argument('--examples', type=int, default=10000)
    p.add_argument('--bits', type=int, default=4, help='thresholds per pixel')
    p.add_argument('--compare', nargs='*', default=['right1', 'down1'], help='also bits that compare two pixels')
    p.add_argument('--compare-bits', type=int, default=2)
    p.add_argument('--layers', nargs='*', default=['256:6:2', '256:1:1', '256:1:1'], help='width:window:stride')
    p.add_argument('--votes', type=int, default=25, help='per class, region and place')
    p.add_argument('--regions', type=int, default=2)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--seconds', type=float, default=0, help='run for this much processor time instead of --steps')
    p.add_argument('--batch', type=int, default=0, help='examples per step, 0: all')
    p.add_argument('--hold', type=int, default=1, help='steps with the same batch')
    p.add_argument('--copies', nargs='*', default=[], choices=['mirror', 'shift'], help='also learn from copies of the training images; use with --batch')
    p.add_argument('--pick', type=int, default=8)
    p.add_argument('--wires', type=int, default=128)
    p.add_argument('--tries', type=int, default=10)
    p.add_argument('--inputs', type=float, default=.3, help='share of the candidate wires that come from the inputs')
    p.add_argument('--sharp0', type=float, default=.4, help='how sharply votes count at the start; as --sharp: no schedule')
    p.add_argument('--sharp', type=float, default=.4)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    if a.mode == 'check':
        check()
        raise SystemExit
    pairs = [offset(name) for name in a.compare]
    X, y, Xt, yt, *both = load(a.folder, a.images, a.examples, a.bits, 'none', False, pairs, a.compare_bits)  # never the official test images
    (X, moves), (Xt, _) = (bits(x, both[i] if both else [], pairs, a.compare_bits) for i, x in enumerate((X, Xt)))
    Z, z = X, y  # what the circuit learns from
    if a.copies:
        def copy(how):
            W, _, _, _, *more = load(a.folder, a.images, a.examples, a.bits, 'none', False, pairs, a.compare_bits, how)
            return bits(W, more[0] if more else [], pairs, a.compare_bits)[0]
        Z = Packed(copy(how) for how in versions(a.copies))  # one after the other, to save memory
        z = np.tile(y, len(versions(a.copies)))
    start = time.perf_counter()
    m = Grid(moves, 14, [tuple(int(v) for v in l.split(':')) for l in a.layers], a.votes, 10, np.random.default_rng(a.seed), a.regions)
    used = learn(m, Z, z, a.steps, a.pick, a.wires, a.inputs, a.sharp0, a.sharp, a.tries, a.seconds, a.batch, hold=a.hold)
    took = time.perf_counter() - start
    train, test = (100 * (m.run(x).argmax(0) != z).mean() for x, z in ((X, y), (Xt, yt)))
    idle = ' '.join(f'{100 * np.mean(np.array(k) == 0):.0f}' for k in np.array_split(m.kept, 5))
    print(f'tuning {test:.2f}% train {train:.2f}% | grids {m.side[1:]} sees {[m.W[l, 0] for l in range(1, m.L + 1)]} | different gates {used.sum()} of {len(used)}, per layer '
          f'{[int(used[m.layer == l].sum()) for l in range(1, m.L + 1)]} | steps without a change {idle}%, kept {np.mean(m.kept):.1f} | {len(m.kept)} steps | {took:.0f} s')
