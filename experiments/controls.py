"""
Two controls for new_region.py, random rule, circuit and curves as there.

  overlap   the region is three windows: 16, 17, 18 (neighbours share 7 of 8 numbers) or 16, 24, 32 (no number in common). `free` only
  noise     every new bit of the region is also flipped with probability f, in the few curves and in the test curves, each on its own, so the
            copies in overlapping windows differ too. Flips weaken all correlations by 1 - 2 f a side, so the old statistics are changed in
            that way. f is not told: tried are 0, .02, .05, .1, .2, .3, the likelihood decides. Bound: the right translation, same noise
"""
import argparse

import numpy as np

import new_region as nr

P, D = nr.P, 608


class Loose(nr.Match):
    step, flip = 1, 0.

    def outside(self):
        return super().outside()

    def first(self, new):
        F, s = self.signs(new, self.outside()), 1 - 2 * self.flip
        return sum(self.likelihood(s * (F @ self.solve(self.outside(), p)), new[:, :, p]) for p in self.places)

    def series(self, new, ridge=.02):
        s, k = 1 - 2 * self.flip, len(self.places)
        def moments(X):
            F = 2 * X[:, :, self.places].astype(np.float32) - 1
            return np.einsum('dep,deq->dpq', F, F, optimize=True) / F.shape[1], F.mean(1)
        key = 'series', self.flip, *self.places
        if key not in self.store:
            M, mean = moments(self.X)
            M, mean = s * s * M + (1 - s * s) * np.eye(k), s * mean
            C = M - mean[:, :, None] * mean[:, None] + ridge * np.eye(k)
            self.store[key] = np.linalg.inv(C), mean, np.linalg.slogdet(C)[1]
        kept, self.store['series', *self.places] = self.store.get(('series', *self.places)), self.store[key]
        out = super().series(new, ridge)
        if kept is None:
            del self.store['series', *self.places]
        else:
            self.store['series', *self.places] = kept
        return out

    def again(self, new, code, trust):
        E = self.X.shape[1]
        L, i = np.zeros((D, D, 2), np.float32), np.arange(D)
        read = new.copy()
        read[:, :, self.region] = new[code // 2][:, :, self.region] ^ (code % 2).astype(np.uint8)[:, None, None]
        for p in self.places:
            near = tuple([p] + [q for q in (p - self.step, p + self.step) if 0 <= q < P and (self.region[q] or self.anchors == 'near')])
            key = near, trust, self.flip, tuple(self.region[list(near)])
            if key not in self.store:
                if ('G', near) not in self.store:
                    F = self.signs(self.X, near)
                    self.store['G', near] = F.T @ F
                s = np.append(np.repeat(np.where(self.region[list(near)], 1 - 2 * self.flip, 1.), D), 1.)
                G = self.store['G', near].astype(np.float64) * s * s[:, None]
                G[np.arange(len(s) - 1), np.arange(len(s) - 1)] = E * (1 + trust)
                G[-1, -1] += 1e-3
                T = np.linalg.inv(G)
                B = -T[:, :D] / T[i, i]
                B[i, i] = 0
                self.store[key] = B.astype(np.float32)
            L += self.likelihood(self.signs(read, near) @ self.store[key], new[:, :, p])
        return L

    def usual(self):
        key = 'usual', self.flip, self.step, self.anchors, *self.places
        if key not in self.store:
            own, X = 2 * np.arange(D), self.held.copy()
            X[:, :, self.region] ^= np.random.default_rng(3).random((D, X.shape[1], int(self.region.sum()))) < self.flip
            self.store[key] = self.total(self.again(X, own, .1), own) / X.shape[1]
        return self.store[key]

    def image(self):
        flip, self.flip, key = self.flip, 0., ('image', self.step, *self.places)
        if key not in self.store:
            self.store[key] = self.rounds(self.held, self.series(self.held)[:, :, ::-1], 0., None, 10.), self.usual()
        (code, value), usual = self.store[key]
        self.flip = flip
        return code, value if value > 1.3 * len(self.held[0]) * usual else -np.inf


def best_flip(m, X, lost, flips):
    """The noise with the highest likelihood per curve of the end"""
    out = []
    for m.flip in flips:
        code, what = m.run(X, None, lost)
        out.append((m.total(m.again(X, code, .1), code), code, m.flip, what))
    return max(out, key=lambda o: o[0])


def run(a):
    W, y, N, yn, Wt, yt = nr.data(a.data)
    Z, _ = nr.circuit(a.seed, 512, 2000, W[:, :8000], y[:8000], f'd{a.data}n8000')
    source, no = nr.draw_rule('random', 1)
    right, scale, store = nr.right_codes(source, no), np.float32(nr.SHARP / (12 * P) ** .5), {}
    worlds = [(np.isin(np.arange(P), w), 0., s, name) for w, s, name in (((16, 17, 18), 1, 'three windows, overlap'), ((16, 24, 32), 8, 'three windows, none in common'))] \
        if a.what == 'overlap' else [(np.arange(P) >= 16, f, 1, f'half, {100 * f:.0f}% flipped') for f in (0., .05, .2)]
    for region, f, step, name in worlds:
        rng = np.random.default_rng(77)
        few, test = nr.change(N, region, source, no), nr.change(Wt, region, source, no)
        for T in (few, test):
            T[:, :, region] ^= rng.random((D, T.shape[1], int(region.sum()))) < f
        m = nr.translator(Z, 512, region, 'bits')

        def wrong(code):
            m.put(1, np.arange(D), code)
            return 100 * float((m.run(test).argmax(0) != yt).mean())
        live = np.zeros((P, m.c.at[-1]), bool)
        bound = wrong(right)
        m.look(live)
        work = live[region][:, :D].any(0)
        print(f'{name}, data {a.data} | wrong with the right translation {bound:.1f}%, nothing {wrong(2 * np.arange(D)):.1f}%', flush=True)
        for n in a.examples:
            for method in ('match', 'free') if a.what == 'noise' else ('free',):
                rows = []
                for draw in range(min(a.draws, 2000 // n)):
                    X, t = few[:, draw * n:(draw + 1) * n], yn[draw * n:(draw + 1) * n]

                    def lost(code):
                        m.put(1, np.arange(D), code)
                        return nr.softmax(m.run(X), t, scale, np.zeros((10, n), np.float32))
                    q = Loose(W, region, dict(match='near', free='none')[method], store)
                    q.step = step
                    _, code, flip, what = best_flip(q, X, lost, a.flips if a.what == 'noise' else (0.,))
                    rows.append((wrong(code) - bound, 100 * (code == right)[work].mean(), 100 * (code == right).mean(), flip))
                r = np.array(rows)
                print(f'  {n} curves, {method}, {len(r)} draws: {r[:, 0].mean():+.1f} ({r[:, 0].min():+.1f} to {r[:, 0].max():+.1f}) | relays at work right {r[:, 1].mean():.0f}%, all {r[:, 2].mean():.0f}% | flips found {sorted(set(r[:, 3]))} | {what}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['overlap', 'noise'])
    p.add_argument('--examples', type=int, nargs='*', default=[20, 50, 200, 1000])
    p.add_argument('--draws', type=int, default=5)
    p.add_argument('--flips', type=float, nargs='*', default=[0., .02, .05, .1, .2, .3])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--seed', type=int, default=1)
    run(p.parse_args())
