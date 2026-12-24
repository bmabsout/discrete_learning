"""
Exchange of parts between B-PAC and shared_scaling.py (one window, no sharing) on MNIST-1D. Written by us; B-PAC's own code is
run by compare.py and bundles.py. The defaults are shared_scaling.learn. Switches towards B-PAC:

  --wiring spine   a gate reads its own predecessor and an input, tables that ignore the predecessor are not allowed
  --wiring inputs  a gate reads any earlier signal, but NEW wires are drawn from the inputs only
  --fixed          the sharpness of the votes stays at its final value
  --heat 0         no noise on the choice: the first of equal candidates wins, the present wire comes first
  --check 0.2      locked split: gains are measured on 80 %, a gate moves only if it also gains on the other 20 %
  --alone          no test of the joint step (B-PAC checks every gate by itself)
  --init pass      start with gates that pass a wire on, instead of random tables
  --keep-dead      unused gates are not drawn anew
  --smooth 0.05    label smoothing
  --pick N         gates per step

  --ova            the loss of scaling.py: logistic, every class for itself. shared_scaling.py and B-PAC use softmax

  mixed.py --check-code    gains and flips against separate evaluation
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.environ.get('REPO', '/home/user/discrete_learning/experiments'))
import numpy as np
from numba import njit
from scaling import Circuit, follow, forward, liveness, mnist1d, readers
from structure_descent import kind


@njit(cache=True, fastmath=True)
def payoffs(d, at, A, B, T, V, live, gates, votes, Z, Y, scale, smooth, q, D, moved, queue, shift, ova=False):
    """q[i, c]: loss with output 0 minus loss with output 1 of gate gates[i], all flips exact, softmax over the counts"""
    start, who = readers(d, A, B, T, live, len(V))
    J, C = len(Z), V.shape[1]
    touched = np.zeros(J, np.bool_)
    a, b = np.empty(J, np.float32), np.empty(J, np.float32)
    for i in range(len(gates)):
        g = gates[i]
        follow(d, at, A, B, T, V, start, who, g, votes, D, moved, queue, shift, touched)
        for c in range(C):
            some = False
            for j in range(J):
                some |= touched[j] and shift[j, c] != 0
            if some and ova:  # every class for itself, as in scaling.py
                e = np.float32(0)
                for j in range(J):
                    if touched[j] and shift[j, c] != 0:
                        w = np.float32(scale if Y[j, c] else -scale)
                        e += np.log1p(np.exp(-w * (Z[j, c] + shift[j, c]))) - np.log1p(np.exp(-w * Z[j, c]))
                q[i, c] = e if V[g, c] else -e
                continue
            if not some:
                q[i, c] = 0
                continue
            ta = tb = np.float32(-1e30)
            for j in range(J):
                a[j] = scale * Z[j, c]
                b[j] = a[j] + (scale * shift[j, c] if touched[j] else 0)
                ta, tb = max(ta, a[j]), max(tb, b[j])
            sa = sb = ga = gb = np.float32(0)
            for j in range(J):
                sa += np.exp(a[j] - ta)
                sb += np.exp(b[j] - tb)
                w = smooth / J + (1 - smooth if Y[j, c] else 0)
                ga += w * a[j]
                gb += w * b[j]
            e = (np.log(sb) + tb - gb) - (np.log(sa) + ta - ga)  # change of the loss if flipped
            q[i, c] = e if V[g, c] else -e
    return 0


@njit(cache=True, fastmath=True)
def losses(Z, Y, scale, smooth, held, ova=False):
    J, out = len(Z), np.zeros(2)
    for c in range(Z.shape[1]):
        if ova:
            for j in range(J):
                out[held[c]] += np.log1p(np.exp(-(scale if Y[j, c] else -scale) * Z[j, c]))
            continue
        t, s, g = np.float32(-1e30), 0., 0.
        for j in range(J):
            t = max(t, scale * Z[j, c])
        for j in range(J):
            z = scale * Z[j, c]
            s += np.exp(z - t)
            g += z * (smooth / J + (1 - smooth if Y[j, c] else 0))
        out[held[c]] += np.log(s) + t - g
    return out


@njit(cache=True, fastmath=True)
def propose(V, q, held, cand, other, now, t0, ban, cost, h, noise):
    """Best candidate and table for one gate. cand[0] is the present wire. Returns gain over now on the proposal cases"""
    K, C = len(cand), V.shape[1]
    o = V[other]
    q0, q1 = np.empty(C, np.float32), np.empty(C, np.float32)
    all0 = all1 = np.float32(0)
    for c in range(C):
        q0[c] = 0 if held[c] else q[c]
        q1[c] = q0[c] * o[c]
        all0 += q0[c]
        all1 += q1[c]
    all0 -= all1
    best, bs, bt, was = np.float32(-1e30), 0, 0, np.float32(0)
    s = np.empty(4, np.float32)
    for i in range(K):
        v, x, z = V[cand[i]], np.float32(0), np.float32(0)
        for c in range(C):
            m = np.float32(v[c])
            x += q0[c] * m
            z += q1[c] * m
        s[3], s[1], s[2], s[0] = z, x - z, all1 - z, all0 - (x - z)
        top, tt = np.float32(-1e30), 0
        for t in range(16):
            if ban[t]:
                continue
            e = np.float32(0)
            for b in range(4):
                if t >> b & 1:
                    e += s[b]
            if kind(t) == 3:
                e -= cost
            if i == 0 and t == t0:
                was = e
            if e > top:
                top, tt = e, t
        top += h * noise[i]
        if top > best:
            best, bs, bt = top, i, t if False else tt
    return best - was, cand[bs], bt


def flipped(t):
    return (t & 9) | ((t & 2) << 1) | ((t & 4) >> 1)


def learn(c, X, Y, rng, steps, wires=128, heat=.3, sharp0=.03, sharp=1., pick=8, wiring='free', fixed=False, check=0., alone=False,
          init='random', keep_dead=False, smooth=0., cost=0., ova=False, watch=None):
    d, at, K, J, votes, C = c.d, c.at, c.K, c.J, c.votes, X.shape[1]
    width = np.diff(at)[1:]
    if wiring == 'spine':
        assert (width == width[0]).all(), 'spines need layers of the same width'
        up = np.arange(at[2], at[-1])
        c.A[up - d], c.B[up - d] = up - width[0], rng.integers(0, d, len(up))
        c.T[up - d] = 10  # passes A on, as in B-PAC
    elif init == 'pass':
        c.T[:] = rng.choice([10, 12], K)
    held = np.zeros(C, np.int64)
    held[rng.permutation(C)[:int(check * C)]] = 1
    V, S, live = np.zeros((at[-1], C), np.uint8), np.zeros((J, C), np.int16), np.zeros(at[-1], bool)
    V[:d] = X
    D, moved, queue, shift = np.zeros((at[-1], C), np.uint8), np.zeros(at[-1], np.uint8), np.zeros(at[-1], np.int64), np.zeros((J, C), np.int16)
    q, taken = np.zeros((pick, C), np.float32), 0
    free, none = np.zeros(16, bool), np.zeros(16, bool)
    spine = np.isin(np.arange(16), [0, 15, 3, 12])  # what does not depend on A
    first = np.isin(np.arange(16), [0, 15])
    for step in range(steps):
        f = step / steps
        scale = np.float32((sharp if fixed else sharp0 * (sharp / sharp0) ** min(1., f / .8)) / votes ** .5)
        h = heat * 2 * scale * max(0., 1 - f / .8)
        liveness(d, at, c.A, c.B, c.T, live)
        dead = np.flatnonzero(~live[d:])
        if len(dead) and not keep_dead and wiring != 'spine':
            c.A[dead], c.B[dead], c.T[dead] = rng.integers(0, c.below[dead]), rng.integers(0, c.below[dead]), rng.integers(1, 15, len(dead))
        forward(d, at, c.A, c.B, c.T, V, votes, S)
        before = losses(S, Y, scale, smooth, held, ova)
        on = d + np.flatnonzero(live[d:])
        gates = rng.choice(on, min(pick, len(on)), replace=False)
        payoffs(d, at, c.A, c.B, c.T, V, live, gates, votes, S, Y, scale, smooth, q, D, moved, queue, shift, ova)
        moves = []
        for i, g in enumerate(gates):
            k = g - d
            side, hi, ban = rng.integers(2), c.below[k], none
            if wiring == 'spine':
                if g >= at[2]:
                    side, ban = 1, spine
                else:
                    ban = first
                hi = d
            elif wiring == 'inputs':
                hi = d
            now, other = (c.A[k], c.B[k]) if side == 0 else (c.B[k], c.A[k])
            cand = np.concatenate([[now], rng.integers(0, hi, wires)])
            t = c.T[k] if side == 0 else flipped(c.T[k])
            bans = ban if side == 0 else np.array([ban[flipped(u)] for u in range(16)])
            noise = rng.gumbel(size=wires + 1).astype(np.float32) if h > 0 else np.zeros(wires + 1, np.float32)
            gain, w, u = propose(V, q[i], held, cand, other, now, t, bans, np.float32(cost * 2 * scale), np.float32(h), noise)
            if gain <= 0:
                continue
            if check:
                new = (u >> (V[w] + 2 * V[other])) & 1
                if ((q[i] * (new - V[g].astype(np.int8)))[held == 1]).sum() <= 0:
                    continue
            moves.append((gain, k, side, w, u if side == 0 else flipped(u)))
        moves.sort(key=lambda m: -m[0])
        while moves:
            old = c.A.copy(), c.B.copy(), c.T.copy()
            for _, k, side, w, u in moves:
                (c.A if side == 0 else c.B)[k] = w
                c.T[k] = u
            if alone:
                break
            forward(d, at, c.A, c.B, c.T, V, votes, S)
            if losses(S, Y, scale, smooth, held, ova)[0] <= before[0] + h:
                break
            c.A[:], c.B[:], c.T[:] = old
            moves = moves[:len(moves) // 2]
        taken += len(moves)
        if watch:
            watch(step, c, scale)
    return liveness(d, at, c.A, c.B, c.T, live), taken


def bad(c, X, y):
    return 100 * float((c.votes_for(X).argmax(0) != y).mean())


def check_code():
    rng = np.random.default_rng(0)
    X, y = rng.integers(0, 2, (12, 60)).astype(np.uint8), rng.integers(0, 4, 60)
    Y = (y == np.arange(4)[:, None]).astype(np.uint8)
    tried = 0
    for ova in (False, True) * 3:
        c = Circuit(12, 4, 20, 3, rng)
        Y = rng.integers(0, 2, (4, 60)).astype(np.uint8) if ova else (y == np.arange(4)[:, None]).astype(np.uint8)
        smooth, scale = .1, np.float32(.4)

        def loss(A, B, T, change=None):
            V = list(X.astype(int))
            for k in range(c.K):
                v = T[k] >> (V[A[k]] + 2 * V[B[k]]) & 1
                V.append(1 - v if change == k else v)
            Z = (2 * np.stack(V[-4 * c.votes:]) - 1).reshape(4, c.votes, 60).sum(1) * float(scale)
            if ova:
                return np.log1p(np.exp(-(2. * Y - 1) * Z)).sum(0)
            w = smooth / 4 + (1 - smooth) * (y == np.arange(4)[:, None])
            return np.log(np.exp(Z).sum(0)) - (w * Z).sum(0)
        V, S, live = np.zeros((c.at[-1], 60), np.uint8), np.zeros((4, 60), np.int16), np.zeros(c.at[-1], bool)
        V[:12] = X
        forward(12, c.at, c.A, c.B, c.T, V, c.votes, S)
        liveness(12, c.at, c.A, c.B, c.T, live)
        none = np.zeros(60, np.int64)
        assert abs(losses(S, Y, scale, smooth, none, ova)[0] - loss(c.A, c.B, c.T).sum()) < 1e-2
        gates = 12 + np.flatnonzero(live[12:])
        q = np.zeros((len(gates), 60), np.float32)
        payoffs(12, c.at, c.A, c.B, c.T, V, live, gates, c.votes, S, Y, scale, smooth, q, np.zeros_like(V), np.zeros(c.at[-1], np.uint8), np.zeros(c.at[-1], np.int64), np.zeros((4, 60), np.int16), ova)
        base = loss(c.A, c.B, c.T)
        for i, g in enumerate(gates):
            k = g - 12
            assert np.abs(loss(c.A, c.B, c.T, k) - base - q[i] * (2. * V[g] - 1)).max() < 1e-4
            cand = np.concatenate([[c.A[k]], rng.integers(0, c.below[k], 6)])
            gain, w, u = propose(V, q[i], none, cand, c.B[k], c.A[k], c.T[k], np.zeros(16, bool), np.float32(0), np.float32(0), np.zeros(7, np.float32))
            real = []
            for s in cand:
                for t in range(16):
                    A, T = c.A.copy(), c.T.copy()
                    A[k], T[k] = s, t
                    real.append(base.sum() - loss(A, c.B, T).sum())
                    if s == w and t == u:
                        mine = real[-1]
            assert abs(mine - gain) < 1e-2 and abs(max(real) - gain) < 1e-2, (mine, gain, max(real))
            tried += 1
    print(f'{tried} gates: flips, gains and the best of all candidates equal a separate evaluation')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check-code', action='store_true')
    p.add_argument('--task', default='mnist1d', help='or an arithmetic task of tasks.py, with --ova')
    p.add_argument('--share', type=float, default=.75)
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--gates', type=int, default=2048)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--wires', type=int, default=128)
    p.add_argument('--heat', type=float, default=.3)
    p.add_argument('--sharp0', type=float, default=.03)
    p.add_argument('--sharp', type=float, default=1.)
    p.add_argument('--pick', type=int, default=8)
    p.add_argument('--wiring', choices=['free', 'inputs', 'spine'], default='free')
    p.add_argument('--fixed', action='store_true')
    p.add_argument('--check', type=float, default=0.)
    p.add_argument('--alone', action='store_true')
    p.add_argument('--init', choices=['random', 'pass'], default='random')
    p.add_argument('--keep-dead', action='store_true')
    p.add_argument('--smooth', type=float, default=0.)
    p.add_argument('--cost', type=float, default=0.)
    p.add_argument('--ova', action='store_true', help='logistic loss of every class for itself, as in scaling.py, instead of softmax')
    a = p.parse_args()
    if a.check_code:
        check_code()
        sys.exit()
    if a.task == 'mnist1d':
        X, Y, Xt, Yt = mnist1d(4000, 8, a.data)
        wrong = lambda c, X, Y: bad(c, X, Y.argmax(0))
    else:
        from tasks import arithmetic
        assert a.ova
        X, Y, Xt, Yt = arithmetic(a.task.replace('_', ' '), a.share, a.seed)
        wrong = lambda c, X, Y: 100 * float(((c.votes_for(X) > 0) != Y).any(0).mean())
    d, J = len(X), len(Y)
    o = {k: v for k, v in vars(a).items() if k not in ('check_code', 'task', 'share', 'data', 'seed', 'gates', 'depth', 'steps')}
    W = a.gates // a.depth
    if a.wiring == 'spine':  # all layers as wide as the last one, with an odd number of votes
        W = J * ((W // J) if (W // J) % 2 else W // J - 1)
    learn(Circuit(d, J, J * 3 if a.wiring == 'spine' else 4 * J, a.depth, np.random.default_rng(0)), X[:, :64], Y[:, :64], np.random.default_rng(0), 3, **{**o, 'wires': 4})
    rng = np.random.default_rng(a.seed)
    c = Circuit(d, J, W, a.depth, rng)
    t = time.process_time()
    size, taken = learn(c, X, Y, rng, a.steps, **o)
    t = time.process_time() - t
    print(json.dumps(dict(test=round(wrong(c, Xt, Yt), 2), train=round(wrong(c, X, Y), 2), cpu=round(t, 1), slots=int(c.K), used=int(size), moves=taken)))
