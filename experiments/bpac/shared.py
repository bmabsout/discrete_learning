"""
Gates shared by all windows of the curve, on MNIST-1D: shared_scaling.py against B-PAC's own trainer for spines.

For B-PAC a sample is one window of one example, as in shared_scaling.py. Its code is not changed. Two functions get a wrapper:
the payoff of a vote is computed from the counts summed over the windows of the example, and the locked split is made of whole
examples. As in B-PAC, gains of all changed cases are added as if they were independent, here also over the windows.

  shared.py ours --gates 512 --pick 4 --steps 6000        shared.py bpac --gates 512 --depth 4 --seconds 60
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.environ.get('REPO', '/home/user/discrete_learning/experiments'), os.environ.get('BPAC', os.path.join(HERE, '..', 'third', 'bpac'))]
import numpy as np
from numba import get_thread_id, njit, prange
import shared_scaling as sh
from scaling import follow, mnist1d, readers

p = argparse.ArgumentParser()
p.add_argument('method', choices=['ours', 'bpac', 'check'])
p.add_argument('--data', type=int, default=7)
p.add_argument('--seed', type=int, default=1)
p.add_argument('--gates', type=int, default=512)
p.add_argument('--depth', type=int, default=4)
p.add_argument('--window', type=int, default=16)
p.add_argument('--stride', type=int, default=2)
p.add_argument('--steps', type=int, default=6000)
p.add_argument('--pick', type=int, default=4)
p.add_argument('--wires', type=int, default=128)
p.add_argument('--heat', type=float, default=.3)
p.add_argument('--sharp0', type=float, default=.03)
p.add_argument('--sharp', type=float, default=1.)
p.add_argument('--ova', action='store_true', help='logistic loss of every class for itself instead of softmax')
p.add_argument('--seconds', type=float, default=60.)
p.add_argument('--k', type=int, default=0)
p.add_argument('--tau', type=float, default=0., help='0: the rule of B-PAC for votes x windows')
p.add_argument('--smooth', type=float, default=.05)
p.add_argument('--val', type=float, default=.2)
p.add_argument('--spc', type=int, default=0)
p.add_argument('--aig', type=float, default=1e-4)
p.add_argument('--joint', action='store_true', help='B-PAC: a stripe must also lower the real pooled loss on both splits, else half of it is taken back')
p.add_argument('--anneal', type=float, default=0.)
a = p.parse_args()


@njit(cache=True, fastmath=True)
def ova_loss(Z, y, scale, prob):
    """Takes the place of shared_scaling.softmax. prob carries the scaled counts"""
    loss = 0.
    for j in range(len(Z)):
        for e in range(Z.shape[1]):
            prob[j, e] = scale * Z[j, e]
            loss += np.log1p(np.exp(-prob[j, e] if y[e] == j else prob[j, e]))
    return loss


@njit(cache=True, fastmath=True)
def ova_effects(d, at, A, B, T, V, live, todo, votes, P, prob, y, scale, D, moved, queue, shift, q):
    """Takes the place of shared_scaling.effects"""
    start, who = readers(d, A, B, T, live, len(V))
    J, C = len(prob), V.shape[1]
    touched = np.zeros(J, np.bool_)
    for g in range(d, len(V)):
        if not todo[g]:
            continue
        follow(d, at, A, B, T, V, start, who, g, votes, D[0], moved[0], queue[0], shift[0], touched)
        r = q[g - d]
        r[:] = 0
        for j in range(J):
            if touched[j]:
                for c in range(C):
                    z = shift[0, j, c]
                    if z:
                        s = np.float32(-1 if y[c // P] == j else 1)
                        r[c] += np.log1p(np.exp(s * (prob[j, c // P] + scale * z))) - np.log1p(np.exp(s * prob[j, c // P]))
        for c in range(C):
            if not V[g, c]:
                r[c] = -r[c]


if a.ova and a.method != 'bpac':
    sh.softmax, sh.effects = ova_loss, ova_effects
if a.method == 'check':  # flips of one gate at one position against a separate evaluation, logistic loss
    rng = np.random.default_rng(0)
    E, P, J, d, scale = 12, 5, 4, 10, np.float32(.4)
    X, y, n = rng.integers(0, 2, (d, E * P)).astype(np.uint8), rng.integers(0, J, E), 0
    for _ in range(3):
        c = sh.Circuit(d, J, 20, 4, rng)

        def run(change=None):
            V = list(X.astype(int))
            for k in range(c.K):
                v = c.T[k] >> (V[c.A[k]] + 2 * V[c.B[k]]) & 1
                if change and change[0] == k:
                    v = v.copy()
                    v[change[1]] ^= 1
                V.append(v)
            Z = (2 * np.stack(V[-J * c.votes:]) - 1).reshape(J, c.votes, E, P).sum((1, 3))
            return Z, np.log1p(np.exp(-(2 * (y == np.arange(J)[:, None]) - 1) * Z * float(scale))).sum(), np.array(V, np.uint8)
        Z, base, V = run()
        prob, live = np.zeros((J, E), np.float32), np.zeros(c.at[-1], bool)
        assert abs(ova_loss(Z, y, scale, prob) - base) < 1e-3
        sh.liveness(d, c.at, c.A, c.B, c.T, live)
        q = np.zeros((c.K, E * P), np.float32)
        ova_effects(d, c.at, c.A, c.B, c.T, V, live, live, c.votes, P, prob, y, scale, np.zeros((1, *V.shape), np.uint8), np.zeros((1, len(V)), np.uint8), np.zeros((1, len(V)), np.int64), np.zeros((1, J, E * P), np.int16), q)
        for g in np.flatnonzero(live[d:]):
            for i in rng.integers(0, E * P, 5):
                assert abs(run((g, i))[1] - base - q[g, i] * (2. * V[d + g, i] - 1)) < 1e-3
                n += 1
    print(n, 'flips right')
    sys.exit()

X, Y, Xt, Yt = mnist1d(4000, 8, a.data)
y, yt = Y.argmax(0), Yt.argmax(0)
(X, P), (Xt, _) = sh.windows(X, 8, a.window, a.stride), sh.windows(Xt, 8, a.window, a.stride)
X, Xt = np.ascontiguousarray(X), np.ascontiguousarray(Xt)
if a.method == 'ours':
    args = a.wires, a.heat, a.sharp0, a.sharp, .5, a.pick
    sh.learn(sh.Circuit(len(X), 10, 80, a.depth, np.random.default_rng(0)), X[:, :20 * P], y[:20], P, np.random.default_rng(0), 3, 8, *args[1:])
    rng = np.random.default_rng(a.seed)
    c = sh.Circuit(len(X), 10, a.gates // a.depth, a.depth, rng)
    t = time.process_time()
    size = sh.learn(c, X, y, P, rng, a.steps, *args)
    t = time.process_time() - t
    bad = lambda X, y: round(100 * float((sh.counts(c, X, P).argmax(0) != y).mean()), 2)
    print(json.dumps(dict(test=bad(Xt, yt), train=bad(X, y), cpu=round(t, 1), slots=int(c.K), used=int(size))))
    sys.exit()

import torch, bpac
from bpac.backends import spine_kernels as sk
torch.set_num_threads(1)
W = a.gates // a.depth // 10 * 10
G, E = W // 10, len(y)
tau1 = a.tau or max(1.8, .35 * (G * P) ** .5, .02 * G * P)
core = bpac.SpineBlock(in_wires=len(X), width=W, depth=a.depth, connectivity='global', subspace_k=a.k or 24, seed=2026 + a.seed)
model = bpac.Sequential(core, bpac.GroupSum(num_classes=10, tau=tau1, label_smoothing=a.smooth))
opt = bpac.BPACOptimizer(model, subspace_k=a.k or None, val_ratio=a.val, aig_reg=a.aig, spines_per_step=10 * a.spc if a.spc else 'auto', seed=100 + a.seed)
held = np.zeros(E, np.float32)
held[np.random.default_rng(a.seed).permutation(E)[:int(a.val * E)]] = 1
held = torch.from_numpy(np.repeat(held, P)).unsqueeze(0)
plain, micro = sk.compute_spine_leave_out_desire, sk.optimize_spine_microstep
spent, last, now = [0.], [time.process_time()], [None] * 4


def payoff(readout, counts_all, h_old_s_n, y_all, channels_s, group_size, loss_fn=None):
    if a.anneal:
        readout.tau = tau1 * a.anneal ** (1 - min(1., (spent[0] + time.process_time() - last[0]) / a.seconds / .8))
    now[:] = counts_all, y_all, channels_s, readout.resolve_tau(group_size)
    pooled = counts_all.view(E, P, 10).sum(1, keepdim=True).expand(E, P, 10).reshape(E * P, 10)
    if not a.ova:
        return plain(readout, pooled, h_old_s_n, y_all, channels_s, group_size, loss_fn)
    t = readout.resolve_tau(group_size)
    z = (pooled[:, channels_s].T.float() - h_old_s_n.float() - group_size * P / 2) / t
    sign = 2. * (channels_s.unsqueeze(1) == y_all.unsqueeze(0)).float() - 1
    return t * (torch.nn.functional.softplus(-sign * z) - torch.nn.functional.softplus(-sign * (z + 1 / t)))


def step(**k):
    if a.val:
        k['in_mask_f'], k['oob_mask_f'] = 1 - held, held
    if not a.joint:
        return micro(**k)
    ad, g = k['adapter'], k['g_idx']
    old = ad.left_in0_slice(g).clone(), ad.anchor_slice(g).clone(), ad.lut_slice(g).clone()
    ok, new = micro(**k)
    counts, ys, ch, tau = now
    d = (new.T.float() - k['h_old_s_n'].float()).view(len(g), E, P).sum(2)  # change of the pooled votes per gate
    base = counts.view(E, P, 10).sum(1).float()
    lab, part = ys.view(E, P)[:, 0], held.view(E, P)[:, 0]

    def loss(z):
        if a.ova:
            l = torch.nn.functional.softplus(-(2 * torch.nn.functional.one_hot(lab, 10) - 1) * (z - G * P / 2) / tau).sum(1)
        else:
            l = torch.nn.functional.cross_entropy(z / tau, lab, reduction='none', label_smoothing=a.smooth)
        return float((l * (1 - part)).sum()), float((l * part).sum())
    was, order = loss(base), torch.nonzero(ok).squeeze(1)
    order = order[torch.randperm(len(order), generator=k['rng_cpu'])]
    while len(order):
        z = base.clone()
        z.index_add_(1, ch[order], d[order].T)
        l = loss(z)
        if l[0] < was[0] and l[1] <= was[1]:
            break
        order = order[:len(order) // 2]
    keep = torch.zeros_like(ok)
    keep[order] = True
    back = ok & ~keep
    if bool(back.any()):
        ad.set_left_in0_slice(g[back], old[0][back])
        ad.set_anchor_all(g[back], old[1][:, back])
        ad.set_lut_all(g[back], old[2][:, back])
    return keep, new


sk.compute_spine_leave_out_desire, sk.optimize_spine_microstep = payoff, step
Xa, Xb = torch.from_numpy(np.ascontiguousarray(X.T)), torch.from_numpy(np.ascontiguousarray(Xt.T))


def bad(x, y):
    with torch.no_grad():
        v = core(x).numpy()
    return round(100 * float((v.reshape(len(y), P, 10, G).sum((1, 3)).argmax(1) != y).mean()), 2)


def used():
    q, n = core.lut4.numpy(), 0
    for s in range(W):
        for l in range(a.depth - 1, -1, -1):
            if q[l, s] in (0, 15, 5, 10):
                break
            n += q[l, s] not in (12, 3)
    return n


class Stop(Exception):
    pass


curve, mark, best = [], [2.], [None]


def watch(r):
    spent[0] += time.process_time() - last[0]
    r['train'] = -bad(Xa, y)
    if best[0] is None or r['train'] >= best[0][0]:
        best[0] = r['train'], bad(Xb, yt), bad(Xa, y), int(used()), r['epoch']
    if spent[0] >= min(mark[0], a.seconds):
        curve.append([round(spent[0], 1), bad(Xb, yt), bad(Xa, y), int(used()), r['epoch'], r['accepted_moves']])
        while mark[0] <= spent[0]:
            mark[0] *= 2
        if spent[0] >= a.seconds:
            raise Stop
    last[0] = time.process_time()


try:
    opt.fit((Xa, torch.from_numpy(np.repeat(y, P).astype(np.int64))), epochs=10 ** 6, verbose=False, callback=watch)
except Stop:
    pass
e, b = curve[-1], best[0]  # the result is the epoch with the least training error
print(json.dumps(dict(test=b[1], train=b[2], last=e[1], cpu=e[0], slots=W * a.depth, used=b[3], epochs=e[4], moves=e[5], curve=[c[:4] for c in curve])))
