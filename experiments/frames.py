"""
Regions and their rules found before any gate is learned, from curves without labels.

Every window of many_regions.py shows its bits under the rule of its region: an unknown signed permutation, unknown borders. If the regions
are renamings of each other, all windows can be brought into one frame, the names of the first window. Then the task is `told`.

WALK. Frames known for windows 0 to p. A regression, fitted to all pairs of neighbours in the frame so far, predicts the bits of the next window
from those of window p. The bits of window p + 1 then have a likelihood under every frame bit's prediction. Read as they are named in window p
(same region), or by the best linear assignment (another region): that one is taken if it is better by more than its length, ln(1216) nats a bit.
Taken for granted: windows 0 and 1 share a rule, and neighbours depend on each other in about the same way everywhere on the curve.
At last every translated window is matched once more, against the regressions from both sides fitted to everything.

  python frames.py check
  python frames.py run --family random --regions 2 4 8 16 --worlds 1 2 3 --curves 2000
"""
import argparse
import time

import numpy as np

import many_regions as mr
from new_region import Match

D, P = mr.D, mr.P
LENGTH = D * np.log(2 * D)


def signs(W):
    return np.concatenate([2 * W.T.astype(np.float32) - 1, np.ones((W.shape[1], 1), np.float32)], 1)


def read(W, code):
    """Window in the frame: code[i] = 2 bit + negated"""
    return W[code // 2] ^ (code % 2).astype(np.uint8)[:, None]


class Pairs:
    """Regression of the bits of one window on those of its neighbour, pairs are added one after another"""

    def __init__(self, ridge):
        self.G, self.H, self.n, self.ridge = np.zeros((D + 1, D + 1)), np.zeros((D + 1, D)), 0, ridge

    def add(self, one, two):
        F = signs(one)
        self.G += F.T @ F
        self.H += F.T @ signs(two)[:, :-1]
        self.n += len(F)

    def fit(self):
        G = self.G.copy()
        G[np.diag_indices(D)] += self.ridge * self.n
        self.B = np.linalg.solve(G, self.H).astype(np.float32)

    def __call__(self, one):
        return signs(one) @ self.B


def walk(W, ridge=.01, eps=.02, again=2):
    """W: (bits, curves, windows). Returns the code of every window and the region numbers"""
    m, codes, region = Match(W[:, :1], np.ones(P, bool), eps=eps), [2 * np.arange(D)] * 2, [0, 0]
    V = [read(W[:, :, p], codes[p]) for p in (0, 1)]
    ahead, notes = Pairs(ridge), []
    ahead.add(*V)
    for p in range(1, W.shape[2] - 1):
        ahead.fit()
        L = m.likelihood(ahead(V[p]), W[:, :, p + 1])
        stay, move = codes[p], Match.choose(L)
        gain = Match.total(L, move) - Match.total(L, stay) - LENGTH
        notes.append(gain)
        codes.append(move if gain > 0 else stay)
        region.append(region[-1] + int(gain > 0))
        V.append(read(W[:, :, p + 1], codes[-1]))
        ahead.add(V[p], V[p + 1])
    region = np.array(region)
    for _ in range(again):  # a region's windows together, seen from both sides, with everything known
        ahead, back = Pairs(ridge), Pairs(ridge)
        for p in range(len(V) - 1):
            ahead.add(V[p], V[p + 1])
            back.add(V[p + 1], V[p])
        ahead.fit(), back.fit()
        for r in range(1, region.max() + 1):
            L = 0.
            for p in np.flatnonzero(region == r):
                L = L + m.likelihood(ahead(V[p - 1]), W[:, :, p])
                if p + 1 < len(V):
                    L = L + m.likelihood(back(V[p + 1]), W[:, :, p])
            code = Match.choose(L)
            for p in np.flatnonzero(region == r):
                codes[p], V[p] = code, read(W[:, :, p], code)
    return np.array(codes), region, np.array(notes)


def right_codes(region, rules):
    """The frame of the first window: its bit i is bit s0[i] of the plain curve"""
    s0, v0 = rules[region[0]]
    out = []
    for r in region:
        back, no = mr.inverse(rules[r])
        out.append(2 * back[s0] + (no[s0] ^ v0))
    return np.array(out)


def run(a):
    plain, y = mr.bits(max(a.curves), a.data)[0]
    for K in a.regions:
        for world in a.worlds:
            region, rules = mr.make_regions(K, world), mr.make_rules(a.family, K, world)
            W, right = mr.translate(plain, region, rules), right_codes(region, rules)
            for n in a.curves:
                start = time.perf_counter()
                codes, found, _ = walk(W[:, :n])
                ok = codes == right
                true, got = np.flatnonzero(np.diff(region)) + 1, np.flatnonzero(np.diff(found)) + 1
                print(f'{a.family} K {K} world {world} data {a.data}, {n} curves | borders {true.tolist()} found {"exactly" if np.array_equal(true, got) else got.tolist()} | bits in the right frame {100 * ok.mean():.1f}%, worst window {100 * ok.mean(1).min():.1f}% | {time.perf_counter() - start:.0f} s', flush=True)


def check():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 2, (D, 30, P)).astype(np.uint8)
    region, rules = mr.make_regions(4, 1), mr.make_rules('random', 4, 1)
    W, right = mr.translate(x, region, rules), right_codes(region, rules)
    s0, v0 = rules[0]
    for p in range(P):  # the right codes bring every window into the names of the first
        assert (read(W[:, :, p], right[p]) == x[s0][:, :, p] ^ v0[:, None]).all()
    one, f = Pairs(.01), Pairs(.01)
    one.add(x[:, :, 0], x[:, :, 1]), one.add(x[:, :, 1], x[:, :, 2]), one.fit()
    F = np.concatenate([signs(x[:, :, 0]), signs(x[:, :, 1])]).astype(float)
    B = np.linalg.solve(F.T @ F + np.diag(np.append(np.full(D, .6), 0)), F.T @ np.concatenate([signs(x[:, :, 1]), signs(x[:, :, 2])])[:, :-1])
    assert np.allclose(B, one.B, atol=1e-3)
    print('the right codes bring all windows into one frame; pairs added one by one give the regression of all')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['check', 'run'])
    p.add_argument('--family', default='random', choices=['turns', 'random'])
    p.add_argument('--regions', type=int, nargs='*', default=[2, 4, 8, 16])
    p.add_argument('--worlds', type=int, nargs='*', default=[1, 2, 3])
    p.add_argument('--curves', type=int, nargs='*', default=[2000])
    p.add_argument('--data', type=int, default=7)
    a = p.parse_args()
    check() if a.mode == 'check' else run(a)
