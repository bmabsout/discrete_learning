"""
B-PAC (arXiv 2612.23184, its public code, unchanged) and scaling.py on MNIST-1D as 320 bits, same gates, same CPU time.
Every line reports CPU seconds of learning only (process_time, one thread; loading, compiling and testing left out).

  compare2.py ours  --gates 2048 --steps 600 ...
  compare2.py bpac  --gates 2048 --depth 4 --seconds 300 ...    prints the errors along the way: marks in CPU seconds
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get('REPO', '/home/user/discrete_learning/experiments')
BPAC = os.environ.get('BPAC', os.path.join(HERE, '..', 'third', 'bpac'))
sys.path[:0] = [REPO, BPAC]
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('method', choices=['ours', 'few', 'bpac', 'dag'])
p.add_argument('--data', type=int, default=7)
p.add_argument('--seed', type=int, default=1)
p.add_argument('--gates', type=int, default=2048)
p.add_argument('--depth', type=int, default=4)
p.add_argument('--steps', type=int, default=600)
p.add_argument('--signal', default='exact')
p.add_argument('--pick', type=int, default=8)
p.add_argument('--batch', type=int, default=4000)
p.add_argument('--wires', type=int, default=128)
p.add_argument('--heat', type=float, default=.3)
p.add_argument('--sharp0', type=float, default=.03)
p.add_argument('--sharp', type=float, default=1.)
p.add_argument('--ratio', type=float, default=.5)
p.add_argument('--price', type=float, default=0.)
p.add_argument('--seconds', type=float, default=60.)
p.add_argument('--k', type=int, default=0, help='candidate wires, 0: the default of the code for few inputs (240 of 320)')
p.add_argument('--tau', type=float, default=0., help='0: auto')
p.add_argument('--smooth', type=float, default=.05)
p.add_argument('--val', type=float, default=.2, help='locked consolidation split')
p.add_argument('--keep', type=float, default=0., help='share of the examples held out to choose the epoch')
p.add_argument('--spc', type=int, default=0, help='spines per class and stripe, 0: auto')
p.add_argument('--aig', type=float, default=1e-4)
p.add_argument('--ova', action='store_true', help='exchange: B-PAC with exact payoffs of the logistic loss of scaling.py')
p.add_argument('--anneal', type=float, default=0., help='exchange: tau falls from this multiple to its value over 80 %% of the time')
a = p.parse_args()
from scaling import mnist1d
X, Y, Xt, Yt = mnist1d(4000, 8, a.data)
y, yt = Y.argmax(0), Yt.argmax(0)

if a.method == 'ours':
    import scaling
    c0 = scaling.Circuit(len(X), 10, 80, a.depth, np.random.default_rng(0))
    scaling.learn(c0, X[:, :64], Y[:, :64], np.random.default_rng(0), a.signal, 3, None, 64, 8, a.price, a.heat, a.sharp, a.ratio, a.sharp0)
    rng = np.random.default_rng(a.seed)
    c = scaling.Circuit(len(X), 10, a.gates // a.depth, a.depth, rng)
    t = time.process_time()
    info = scaling.learn(c, X, Y, rng, a.signal, a.steps, None, a.batch, a.wires, a.price, a.heat, a.sharp, a.ratio, a.sharp0)
    t = time.process_time() - t
    bad = lambda X, y: 100 * float((c.votes_for(X).argmax(0) != y).mean())
    print(json.dumps(dict(test=round(bad(Xt, yt), 2), train=round(bad(X, y), 2), cpu=round(t, 1), slots=int(c.K), used=int(info['size']))))
elif a.method == 'few':  # shared_scaling.py with one window of all 40 numbers: softmax loss, scores and moves `pick` gates per step
    import shared_scaling as sh
    c0 = sh.Circuit(len(X), 10, 80, a.depth, np.random.default_rng(0))
    sh.learn(c0, np.ascontiguousarray(X[:, :64]), y[:64], 1, np.random.default_rng(0), 3, 8, a.heat, a.sharp0, a.sharp, a.ratio, a.pick)
    rng = np.random.default_rng(a.seed)
    c = sh.Circuit(len(X), 10, a.gates // a.depth, a.depth, rng)
    t = time.process_time()
    size = sh.learn(c, X, y, 1, rng, a.steps, a.wires, a.heat, a.sharp0, a.sharp, a.ratio, a.pick)
    t = time.process_time() - t
    bad = lambda X, y: 100 * float((sh.counts(c, X, 1).argmax(0) != y).mean())
    print(json.dumps(dict(test=round(bad(Xt, yt), 2), train=round(bad(X, y), 2), cpu=round(t, 1), slots=int(c.K), used=int(size))))
else:
    import torch, bpac
    torch.set_num_threads(1)
    from bpac.backends.cpu_runtime import cpu_simd_isa
    W = a.gates // a.depth // 10 * 10
    if a.method == 'bpac':
        core = [bpac.SpineBlock(in_wires=320, width=W, depth=a.depth, connectivity='global', subspace_k=a.k or 24, seed=2026 + a.seed)]
    else:  # the solver of the package for stacks of layers with free wiring to the layer before
        core = [bpac.LUTLayer(320 if i == 0 else W, W, subspace_k=a.k or 32, seed=2026 + a.seed + 100 * i) for i in range(a.depth)]
    model = bpac.Sequential(*core, bpac.GroupSum(num_classes=10, tau=a.tau or 'auto', label_smoothing=a.smooth))
    opt = bpac.BPACOptimizer(model, subspace_k=a.k or None, val_ratio=a.val, aig_reg=a.aig, spines_per_step=10 * a.spc if a.spc else 'auto', seed=100 + a.seed)
    order = np.random.default_rng(a.seed).permutation(4000)
    held, use = np.split(order, [int(a.keep * 4000)])
    T = lambda X, y: (torch.from_numpy(np.ascontiguousarray(X.T)), torch.from_numpy(y.astype(np.int64)))
    Xa, Xb = torch.from_numpy(np.ascontiguousarray(X.T)), torch.from_numpy(np.ascontiguousarray(Xt.T))

    def predict(x):
        with torch.no_grad():
            v = x
            for l in core:
                v = l(v)
            return v.reshape(len(x), 10, -1).sum(2).argmax(1).numpy()

    def used():
        """Real two-input gates that the votes depend on"""
        if a.method == 'bpac':
            q, n = core[0].lut4.numpy(), 0
            for s in range(W):
                for l in range(a.depth - 1, -1, -1):
                    if q[l, s] in (0, 15, 5, 10):
                        break
                    n += q[l, s] not in (12, 3)
            return n
        live, n = np.ones(W, bool), 0
        for i in range(a.depth - 1, -1, -1):
            q, l, r = core[i].lut4.numpy(), core[i].left_idx.numpy().astype(int), core[i].right_idx.numpy().astype(int)
            A, B = ~np.isin(q, (0, 15, 5, 10)), ~np.isin(q, (0, 15, 3, 12))
            n += int((live & A & B).sum())
            new = np.zeros(320 if i == 0 else W, bool)
            new[l[live & A]] = new[r[live & B]] = True
            live = new
        return n

    class Stop(Exception):
        pass
    curve, spent, last, best = [], [0.], [time.process_time()], [-1., None]

    def watch(r):
        spent[0] += time.process_time() - last[0]
        row = [round(spent[0], 1), round(100 * float((predict(Xb) != yt).mean()), 2), round(100 * float((predict(Xa) != y).mean()), 2), int(used()), r['epoch'], r['accepted_moves']]
        if len(held) and r['val_acc'] >= best[0]:
            best[:] = r['val_acc'], row
        curve.append(row)
        last[0] = time.process_time()
        if spent[0] >= a.seconds:
            raise Stop
    from bpac.backends import spine_kernels as sk
    plain, tau1 = sk.compute_spine_leave_out_desire, model[-1].resolve_tau(W // 10)

    def payoff(readout, counts_all, h_old_s_n, y_all, channels_s, group_size, loss_fn=None):
        if a.anneal:
            f = min(1., (spent[0] + time.process_time() - last[0]) / a.seconds / .8)
            readout.tau = tau1 * a.anneal ** (1 - f)
        if not a.ova:
            return plain(readout, counts_all, h_old_s_n, y_all, channels_s, group_size, loss_fn)
        t = readout.resolve_tau(group_size)  # one vote moves the margin 2 c - G by 2, so the slope per vote is 1 / tau as before
        z = (counts_all[:, channels_s].T.float() - h_old_s_n.float() - group_size / 2) / t
        sign = 2. * (channels_s.unsqueeze(1) == y_all.unsqueeze(0)).float() - 1
        return t * (torch.nn.functional.softplus(-sign * z) - torch.nn.functional.softplus(-sign * (z + 1 / t)))
    if a.ova or a.anneal:
        sk.compute_spine_leave_out_desire = payoff
    try:
        opt.fit(T(X[:, use], y[use]), val_data=T(X[:, held], y[held]) if len(held) else None, epochs=100000, verbose=False, callback=watch)
    except Stop:
        pass
    end, marks, m = curve[-1], [], 2.
    for r in curve:
        if r[0] >= m:
            marks.append(r[:4])
            while m <= r[0]:
                m *= 2
    out = dict(test=end[1], train=end[2], cpu=end[0], slots=W * a.depth, used=end[3], epochs=end[4], moves=end[5], isa=cpu_simd_isa())
    if best[1]:
        out['chosen'] = best[1][:5]
    print(json.dumps({**out, 'curve': marks}))
