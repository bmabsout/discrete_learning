"""
Circuits that find the position themselves: discover_sharing.learn, unchanged, as the quoted runs used it (one common pattern,
single gates may split off at single positions at price .3, no position bits), with the folds and counts of big.py and errors on the way.

  python split.py --data 7 --fold 0 --gates 2048 --steps 20000        held-out error every --every steps
  python split.py --data 50 --fold -1 --gates 2048 --steps 20000      all 4000 curves; test curves at the end, and at 5000 steps
                                                                      to compare with the quoted runs (no choice is made on them)
The votes count equally sharply all the time, so a run of 20000 steps passes through the end state of a run of 5000.
An unfinished run is kept in states/ and continues with the same command.
"""
import argparse, json, os, sys, time
import numpy as np
import discover_sharing as ds
from images import Kept
from structure_descent import kind
from big import nats
from blind import arrays

HERE = os.path.dirname(os.path.abspath(__file__))


def look(m, X, y):
    """Error in percent and nats per curve (mixture over the sharpness, as in big.py). Leaves m as it is"""
    c, Z = m.c, np.zeros((m.J, X.shape[1]), np.int64)
    for p in range(m.P):
        V, S = np.zeros((m.at[-1], X.shape[1]), np.uint8), np.zeros((m.J, X.shape[1]), np.int16)
        V[:c.d] = X[:, :, p]
        ds.forward(c.d, m.at, *m.gates(p), V, c.votes, S)
        Z += S
    mix = np.array([nats(Z, y, s / (c.votes * m.P) ** .5).sum() for s in np.geomspace(.05, 30, 20)] + [len(y) * np.log(10)])
    return [round(100 * float((Z.argmax(0) != y).mean()), 3), round(float(mix.min() - np.log(np.exp(mix.min() - mix).mean())) / len(y), 4)]


def used(m):
    """[places, places that need both inputs, distinct, distinct that need both] as discover_sharing.sizes, and gates that split off (places)"""
    live = np.zeros((m.P, m.c.at[-1]), bool)
    m.look(live)
    use, out = live[:, m.c.d:], []
    real = np.array([kind(t) == 3 for t in range(16)])[m.T[:m.P]]
    for u in (use, use & real):
        out += [int(u.sum()), int((u & (m.who < 0)).sum() + (u & (m.who == 0)).any(0).sum())]
    return [out[0], out[2], out[1], out[3]], int((use & (m.who < 0)).sum()), live


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--gates', type=int, default=2048)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--every', type=int, default=1000)
    p.add_argument('--price', type=float, default=.3)
    p.add_argument('--start', default='', help='a circuit in saved/ to go on from, with new random numbers')
    p.add_argument('--before', type=int, default=0, help='steps that this circuit has behind it, only for the rows')
    a = p.parse_args()
    X, y, Xt, yt = arrays(a.data, a.fold, blind=True)
    X, Xt = np.ascontiguousarray(X), np.ascontiguousarray(Xt)
    rng, rows = np.random.default_rng(a.seed), []
    name = f'd{a.data}_f{a.fold}_g{a.gates}_s{a.seed}_n{a.steps}' + f'_price{a.price:g}' * (a.price != .3) + f'_after{a.before}' * bool(a.start)
    os.makedirs(os.path.join(HERE, 'states'), exist_ok=True)
    state = Kept(os.path.join(HERE, 'states', name), also=rows)
    m = ds.Shared(len(X), 10, a.gates // 4, 4, X.shape[2], rng, 0)
    m.free = True
    if a.start:
        rng, old = np.random.default_rng([a.seed, a.before]), np.load(os.path.join(HERE, 'saved', a.start))
        m.A[:], m.B[:], m.T[:], m.who[:] = old['A'], old['B'], old['T'], old['who']
        if not os.path.exists(state.path):
            rows.append(dict(step=a.before, train=look(m, X, y), held=look(m, Xt, yt)))
            print(json.dumps(rows[-1]), file=sys.stderr, flush=True)

    def row(done):
        n, off, _ = used(m)
        r = dict(step=done, train=look(m, X, y), used=n, split=off, seconds=round(state.seconds()))
        if a.fold >= 0:
            r['held'] = look(m, Xt, yt)
        elif done == 5000:
            r['test'] = look(m, Xt, yt)
        return r

    def watch(step, live):
        if (step + 1) % a.every == 0 and step + 1 < a.steps:
            rows.append(row(a.before + step + 1))
            print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    ds.learn(m, X, y, rng, a.steps, 8, price=a.price, sharp0=1.4, sharp=1.4, together=True, inputs=.5, single=True, resume=bool(a.start), watch=watch, state=state)
    end = row(a.before + a.steps)
    end['test' if a.fold < 0 else 'held'] = look(m, Xt, yt)
    assert abs(100 * float((m.run(Xt).argmax(0) != yt).mean()) - end['test' if a.fold < 0 else 'held'][0]) < 1e-3
    import resource
    print(json.dumps(dict(rows=rows, end=end, memory=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))))
    os.makedirs(os.path.join(HERE, 'saved'), exist_ok=True)
    np.savez_compressed(os.path.join(HERE, 'saved', 'split_' + name), A=m.A, B=m.B, T=m.T, who=m.who)
    state.done()
