"""
new_region.py on task B of many_regions.py: the same worlds (borders, rules), the largest region gets the unseen rule, the same few
curves and the same 10000 test curves. Old world: the curves to learn from, as the regions' old rules show them.

Curves, by the rule of many_regions.py (9dd973c3): learned from 0 to 14999, the few curves are 15000 to 15000 + few - 1, 16000 to 17999
only choose settings, 10000 fixed test curves. The matching sees the old curves 0 to 14999 and the few, no other curve of the new world.

  told circuit / told network   learned once on plain bits; the regions that did not change are undone by their known rules
  match, free                   new_region.py with and without anchors. The labels only choose between the images (loss of the circuit)
  match once, free once         only the first linear assignment of these, no rounds: what plain matching of statistics gives
  sinkhorn                      labels only: a soft signed permutation in front of the frozen told network, by gradient. How long and how
                                fast is chosen on the 2000 held curves, generous as for the other opponents of the benchmark

  python new_region_bench.py --family random --regions 2 --seeds 1 [--seconds 600]
"""
import argparse
import json
import os
import time

import numpy as np

import many_regions as mr
import new_region as nr

HERE, D, P = os.path.dirname(os.path.abspath(__file__)), mr.D, mr.P


def bits(a):
    """(bits, classes) to learn from, to choose settings, to test, and the 1000 further curves"""
    assert a.examples <= 15000
    x, y, xt, yt = mr.curves(mr.POOL, a.data, mr.POOL, mr.TESTS)
    parts = [(x[:a.examples], y[:a.examples]), (x[16000:], y[16000:]), (xt, yt), (x[15000:16000], y[15000:16000])]
    out = []
    for b, (_, z) in zip(mr.encode(mr.ks.ENCODING, parts[0][0], [p[0] for p in parts]), parts):
        w, n = mr.window_bits(b, mr.ks.WINDOW, 1)
        out.append((w.reshape(D, -1, P), z.astype(int)))
    return out


def bound(method, a, plain):
    """The circuit or network of the plain task, kept in a file"""
    o = argparse.Namespace(method=method, rare=0, gates=a.gates, batch=2048, sharp=1.4, seconds=a.seconds, width=256, drop=0., rate=.001, steps=0, epochs=30, decay=1., share=0.)
    path, whole = f'{HERE}/bench_{method}_{a.data}_{a.examples}_{a.gates}_{a.seconds:g}', np.zeros(P, int)
    if method == 'told':
        if not os.path.exists(path + '.npz'):
            c = mr.first_learning(o, 1, plain, whole)[0][0]
            np.savez(path, c.A, c.B, c.T)
        c = mr.Circuit(D, 10, a.gates // 4, 4, np.random.default_rng(1))
        f = np.load(path + '.npz')
        c.A[:], c.B[:], c.T[:] = (f[f'arr_{i}'] for i in range(3))
        return c
    import torch
    torch.set_num_threads(1)
    if not os.path.exists(path + '.pt'):
        torch.save(mr.first_learning(o, 1, plain, whole)[0].state_dict(), path + '.pt')
    m = mr.make_net('net_told', whole, D, 256)
    m.load_state_dict(torch.load(path + '.pt'))
    return m


def sinkhorn(net, some, held, test, region, rule, a):
    """Bits of the changed region pass a doubly stochastic mixture of new bits and their opposites, then the old rule is undone and the frozen network votes"""
    import torch
    F = torch.nn.functional
    back, no = mr.inverse(rule)
    on = torch.tensor(np.flatnonzero(region))
    for p in net.parameters():
        p.requires_grad_(False)
    net.eval()
    x, y = some
    sign = torch.tensor(1. - 2 * no[:, None]).float()

    def soft(U, T, rounds=10):
        A = U / T
        for _ in range(rounds):
            A = A - A.logsumexp((1, 2), keepdim=True)
            A = A - A.logsumexp((0, 2), keepdim=True)
        A = (A - A.logsumexp((1, 2), keepdim=True)).exp()
        return A[:, :, 0] - A[:, :, 1]  # (old bits, new bits), negative: negated

    def read(M, x):
        z = x.float()
        z[:, :, on] = (torch.einsum('od,edp->eop', M, 2 * z[:, :, on] - 1)[:, back] * sign + 1) / 2
        return z
    wrong = lambda M, x, y: 100 * float((torch.cat([net(read(M, p)) for p in x.split(500)]).argmax(1).numpy() != y).mean())
    best, target = None, torch.tensor(y).long()
    for rate in (.03, .3):
        torch.manual_seed(1)
        U = (.01 * torch.randn(D, D, 2)).requires_grad_(True)
        o = torch.optim.Adam([U], rate)
        for step in range(a.soft + 1):
            T = 1. - .8 * step / a.soft
            if step in (0, 10, 30, 100, 300, 1000):
                with torch.no_grad():
                    M = soft(U, T)
                    h = wrong(M, *held)
                    if best is None or h < best[0]:
                        best = h, wrong(M, *test), step, rate
            i = torch.randint(len(x), (min(100, len(x)),))
            o.zero_grad()
            F.cross_entropy(net(read(soft(U, T), x[i])), target[i]).backward()
            o.step()
    return best


def run(a):
    *plain, fresh = bits(a)
    circuit, net = bound('told', a, plain), None if a.no_net else bound('net_told', a, plain)
    say = lambda **k: print(json.dumps(k), flush=True)
    both = lambda W, y: {'circuit': round(mr.wrong([circuit], [mr.fp.pack(W)], y), 2), **({} if net is None else {'net': round(mr.net_wrong(net, mr.tensors([(W, y)])[0][0], y), 2)})}
    say(bound=both(*plain[2]), gates=a.gates, seconds=a.seconds, examples=a.examples, data=a.data)
    for world in a.seeds:
        region, rules = mr.make_regions(a.regions, world), mr.make_rules(a.family, a.regions, world)
        r = int(np.bincount(region).argmax())
        on = region == r
        old, (few_x, few_y) = mr.translate(plain[0][0], region, rules), fresh
        after = [rules[-1] if i == r else rules[i] for i in range(a.regions)]
        few_x, test = mr.translate(few_x, region, after), mr.translate(plain[2][0], region, after)
        undo = [mr.inverse(q) for q in rules]

        def plainly(W, code):
            """What the bound reads: the changed region through the translation, then all old rules undone"""
            V = W.copy()
            V[:, :, on] = W[code // 2][:, :, on] ^ (code % 2).astype(np.uint8)[:, None, None]
            return mr.translate(V, region, undo)
        # new bit j is bit source[j] of the plain curve, and so was old bit i
        back, no = mr.inverse(rules[-1])
        s, v = rules[r]
        right = 2 * back[s] + (no[s] ^ v)
        assert (plainly(few_x[:, :50], right) == fresh[0][:, :50]).all()
        say(world=world, family=a.family, regions=a.regions, positions=int(on.sum()), at=[int(np.flatnonzero(on)[0]), int(np.flatnonzero(on)[-1]) + 1], nothing=both(plainly(test, 2 * np.arange(D)), plain[2][1]))
        store = {}
        for n in a.few:
            X, y = few_x[:, :n], few_y[:n]

            def lost(code):
                Z = mr.count(circuit, mr.fp.pack(plainly(X, code)))[:, :n] * 1.4 / (circuit.votes * P) ** .5
                return float((np.log(np.exp(Z - Z.max(0)).sum(0)) + Z.max(0) - Z[y, np.arange(n)]).sum())
            for method in ('match', 'free'):
                for rounds in (30, 0):
                    start, m = time.perf_counter(), nr.Match(old, on, dict(match='near', free='none')[method], store)
                    m.most = rounds
                    code, what = m.run(X, None, lost)
                    say(world=world, few=n, method=method + ('' if rounds else ' once'), wrong=both(plainly(test, code), plain[2][1]), right=round(100 * float((code == right).mean()), 1), what=what, time=round(time.perf_counter() - start, 1))
            if net is not None and a.soft:
                start = time.perf_counter()
                t = lambda W, z: (mr.tensors([(mr.translate(W, region, [(np.arange(D), np.zeros(D, np.uint8)) if i == r else u for i, u in enumerate(undo)]), z)])[0])
                held = mr.translate(plain[1][0], region, after)
                h, w, step, rate = sinkhorn(net, t(X, y), t(held, plain[1][1]), t(test, plain[2][1]), on, rules[r], a)
                say(world=world, few=n, method='sinkhorn', wrong={'net': round(w, 2)}, held=round(h, 2), step=step, rate=rate, time=round(time.perf_counter() - start, 1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--family', default='random', choices=['turns', 'random'])
    p.add_argument('--regions', type=int, default=2)
    p.add_argument('--seeds', type=int, nargs='*', default=[1])
    p.add_argument('--few', type=int, nargs='*', default=[50, 200, 1000])
    p.add_argument('--data', type=int, default=7)
    p.add_argument('--examples', type=int, default=15000)
    p.add_argument('--gates', type=int, default=2048)
    p.add_argument('--seconds', type=float, default=600.)
    p.add_argument('--soft', type=int, default=300, help='steps of sinkhorn, 0: without it')
    p.add_argument('--no-net', dest='no_net', action='store_true')
    run(p.parse_args())
