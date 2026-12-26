"""
Do our circuits gain from more gates at 4000 examples? The learner is fast_place.Fast, unchanged. New here: folds of the training
curves as batches/baselines.py makes them (tuning, never a test curve), processor time as the clock, gates counted as there.

  python big.py data                                   the arrays are those of the relaxed network, one by one
  python big.py learn --data 7 --fold 0 --gates 8192   trains on 3200 of the 4000, measures on the other 800
  python big.py learn --data 50 --fold -1 --gates 8192 trains on all 4000; the test curves are read once, at the end
"""
import argparse, json, os, sys, time
import numpy as np
import discover_sharing as ds, fast_place as fp
import input_bits as ib
from scaling import Circuit
from structure_descent import kind

GOOD = 'levels:16+slope:16:1,2,3+compare:16:2,3,4'
KEEP = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'saved')


def place_bits(W, P):
    after = (np.arange(P) > np.arange(P - 1)[:, None]).astype(np.uint8)
    return np.concatenate([W, np.broadcast_to(after[:, None], (P - 1, W.shape[1], P))])


def arrays(data, fold, n=4000, blind=False):
    """(bits, classes, bits to measure on, classes): fold -1 gives the test curves, 0 to 4 the held-out fifth"""
    x, y, xt, yt = ib.curves(n, data)
    x[:, 20:], xt[:, 20:] = -x[:, 20:], -xt[:, 20:]
    if fold >= 0:
        order, held = np.random.default_rng(0).permutation(n), np.zeros(n, bool)  # as in baselines.py
        held[order[fold * n // 5:(fold + 1) * n // 5]] = True
        x, y, xt, yt = x[~held], y[~held], x[held], y[held]
    out = []
    for groups in ib.encode(GOOD, x, (x, xt)):
        w, P = ib.window_bits(groups, 8, 1)
        out.append(w.reshape(len(w), -1, P) if blind else place_bits(w.reshape(len(w), -1, P), P))
    return out[0], y, out[1], yt


def used(c, live):
    """As baselines.used and discover_sharing.sizes: (places, both inputs) and the same with a shared gate counted once"""
    use = live[c.d:]
    both = use & (np.array([kind(t) == 3 for t in range(16)])[c.T])
    return [int(use.sum()) * 33, int(both.sum()) * 33, int(use.sum()), int(both.sum())]


def nats(Z, y, scale):
    top = Z.max(0)
    return np.log(np.exp(scale * (Z - top)).sum(0)) + scale * (top - Z[y, np.arange(len(y))])


def look(c, W, y):
    V = np.zeros((c.at[-1],) + W.shape[1:], np.uint64)
    V[:c.d] = W
    for k in range(c.d, c.at[-1]):
        fp.compute_whole(V, k, c.A[k - c.d], c.B[k - c.d], c.T[k - c.d])
    Z = np.zeros((c.J, 64 * W.shape[2]), np.int32)
    fp.count_votes(V, c.at[-2], c.votes, Z, np.ones(c.at[-1], bool))
    return Z[:, :len(y)]


def report(c, W, y, sharp):
    Z = look(c, W, y)
    right = Z[y, np.arange(len(y))]
    other = np.where(np.arange(10)[:, None] == y, -10 ** 9, Z).max(0)
    mix = np.array([nats(Z, y, s / (c.votes * 33) ** .5).sum() for s in np.geomspace(.05, 30, 20)] + [len(y) * np.log(10)])
    return Z, dict(wrong=round(100 * float((Z.argmax(0) != y).mean()), 3), margin=[round(float(q / (c.votes * 33) ** .5), 2) for q in np.quantile(right - other, (.01, .1, .5))],
                   nats=round(float(mix.min() - np.log(np.exp(mix.min() - mix).mean())) / len(y), 4))  # per curve, the mixture over sharpness


def learn(a):
    X, y, Xt, yt = arrays(a.data, a.fold, blind=a.blind)
    order = np.random.default_rng(12345).permutation(len(y))
    W, Wt, y = fp.pack(X, order), fp.pack(Xt), y[order]
    rng = np.random.default_rng(a.seed)
    c = Circuit(len(X), 10, a.gates // 4, 4, rng)
    s, clock, rows, drawn = fp.Fast(c, W, y, a.sharp, a.batch), 0., [], -1
    marks = [t for t in (60, 120, 240, 480, 900, 1350, 1800, 2700, 3600, 5400) if t < a.seconds] + [a.seconds]
    for mark in marks:
        begin = time.process_time()
        while clock + time.process_time() - begin < mark:
            if a.silence and s.tries // 1000 != drawn and s.tries >= a.silence_from:
                drawn = s.tries // 1000
                s.silence(a.silence, np.random.default_rng((a.seed, 77, drawn)))
            s.step(rng)
        clock += time.process_time() - begin
        _, on = report(c, W, y, a.sharp)
        row = dict(t=mark, tries=s.tries, accepted=s.accepted, gates=int(s.live[s.d:].sum()), loss=round(s.loss, 1), train=on['wrong'], margin=on['margin'])
        if a.fold >= 0:
            row['held'] = report(c, Wt, yt, a.sharp)[1]
        rows.append(row)
        print(json.dumps(row), file=sys.stderr, flush=True)
    Z, end = report(c, Wt, yt, a.sharp)
    there = fp.wrong_there(c, Xt, yt)  # the plain evaluation of fast_place.py
    assert abs(there - end['wrong']) < 1e-3, (there, end)
    os.makedirs(KEEP, exist_ok=True)
    np.savez_compressed(os.path.join(KEEP, f'd{a.data}_f{a.fold}_g{a.gates}_s{a.seed}_sharp{a.sharp:g}_b{a.batch}_q{a.silence:g}' + '_blind' * a.blind), A=c.A, B=c.B, T=c.T, Z=Z.astype(np.int32), y=yt)
    live = np.zeros(c.at[-1], bool)
    fp.find_live(c.d, c.at[-2], c.A, c.B, c.T, live)
    import resource
    print(json.dumps(dict(rows=rows, end=end, used=used(c, live), memory=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))))


def same_data():
    sys.path.insert(0, 'batches')
    import baselines as bl
    for data in (50, 53, 7):
        x, y, xt, yt = bl.load('half-mirrored', 4000, data, 'good')
        F, Ft = bl.good_bits(x, (x, xt))
        X, z, Xt, zt = arrays(data, -1)
        assert (y == z).all() and (yt == zt).all()
        for f, w in ((F, X), (Ft, Xt)):
            n, bits = len(f), f.shape[1] // 40
            f, row, seen = f.reshape(n, bits, 40).astype(np.uint8), 0, 0
            b = 0
            for part in GOOD.split('+'):
                name, *args = part.split(':')
                for w0 in ib.filters(name, args[1] if len(args) > 1 else ''):
                    r = len(w0)
                    left = (r - 1) // 2  # good_bits pads (40 - places) // 2 on the left
                    for _ in range(int(args[0])):
                        for o in range(8 - r + 1):
                            pos = np.arange(33) + o + left
                            assert (w[row] == f[:, b][:, pos]).all(), (part, row)
                            row += 1
                        seen |= 1 << b
                        b += 1
            assert b == bits and row == len(w) - 32, (b, bits, row, len(w))
        a = argparse.Namespace(data=data, examples=4000, window=8, stride=1, encoding=GOOD, half_mirrored=True, shuffled=False, half_shuffled=False, flip=0., place=True)
        for u, v in zip(ds.prepare(a), (X, z, Xt, zt)):
            assert u.shape == v.shape and (u == v).all()
        print(f'data {data}: {len(y)} curves to learn, {len(yt)} test curves; classes equal, all {bits} bits of every place equal those of baselines.py; all arrays equal those of fast_place.py')
        if data == 7:
            order, held = np.random.default_rng(0).permutation(4000), np.zeros(4000, bool)
            u = arrays(7, 0)
            print('fold 0:', [q.shape for q in u])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['data', 'learn'])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--gates', type=int, default=2048)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--sharp', type=float, default=1.4)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--silence', type=float, default=0.)
    p.add_argument('--silence-from', type=int, default=0)
    p.add_argument('--seconds', type=int, default=1800)
    p.add_argument('--blind', action='store_true', help='without the 32 position bits')
    a = p.parse_args()
    same_data() if a.mode == 'data' else learn(a)
