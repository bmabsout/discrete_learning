"""
B-PAC's trainer for bundles of coupled lanes (reconv_nonskip_adder17.py: exact flips where paths meet, 2-gate edits, locked
20% split, wires to inputs and to the lanes of the bundle), applied to other tasks. The file itself is not changed: a copy in
memory gets the number of outputs, the time marks, the consolidation share and tau as parameters, and its diagnostics are off.

  bundles.py --task mnist1d --gates 2048 --bw 2 --depth 4 --seconds 60
  bundles.py --task 'add 8' --share 0.05 --gates 1200 --bw 4 --depth 8
"""
import argparse, dataclasses, json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get('REPO', '/home/user/discrete_learning/experiments')
BPAC = os.environ.get('BPAC', os.path.join(HERE, '..', 'third', 'bpac'))
sys.path[:0] = [REPO, BPAC]
import numpy as np
import torch
import bpac
torch.set_num_threads(1)

p = argparse.ArgumentParser()
p.add_argument('--task', default='mnist1d')
p.add_argument('--data', type=int, default=7)
p.add_argument('--share', type=float, default=.75)
p.add_argument('--seed', type=int, default=1)
p.add_argument('--gates', type=int, default=2048)
p.add_argument('--depth', type=int, default=4)
p.add_argument('--bw', type=int, default=4)
p.add_argument('--k', type=int, default=36)
p.add_argument('--step', type=int, default=2, help='bundles per channel and stripe')
p.add_argument('--val', type=float, default=.2)
p.add_argument('--tau', type=float, default=0.)
p.add_argument('--smooth', type=float, default=0.)
p.add_argument('--aig', type=float, default=3e-5)
p.add_argument('--seconds', type=float, default=60.)
a = p.parse_args()
a.task = a.task.replace('_', ' ')

digits = a.task == 'mnist1d'
if digits:
    from scaling import mnist1d
    X, Y, Xt, Yt = mnist1d(4000, 8, a.data)
    J = 5  # not used
    channels = 10
else:
    from tasks import arithmetic
    X, Y, Xt, Yt = arithmetic(a.task, a.share, a.seed)
    J = len(Y)
    channels = 2 * J
src = open(os.path.join(BPAC, 'reconv_nonskip_adder17.py')).read()


def sub(old, new, count=1):
    global src
    assert src.count(old) >= 1, old
    src = src.replace(old, new) if count == 0 else src.replace(old, new, count)


sub('num_channels = 34 if is_adder17 else 10', f'num_channels = {channels}')
sub('cnt_v.view(-1, 17, 2)', f'cnt_v.view(-1, {J}, 2)')
sub('cnt_tr.view(n_tr, 17, 2).float() / tau_val, dim=-1).view(n_tr, 34)', f'cnt_tr.view(n_tr, {J}, 2).float() / tau_val, dim=-1).view(n_tr, {2 * J})')
sub('do_diag = (step % spec.diag_every) == 0', 'do_diag = False')
sub('tau_val = default_tau(bundles_per_ch)', f'tau_val = {a.tau} or default_tau(bundles_per_ch)')
sub('int(round(0.8 * n_tr))', f'int(round({1 - a.val} * n_tr))')
if not a.val:
    sub('(gain_oob > 5e-6 * pm_val)', '(gain_oob > -1.)')
sub('        val_acc_now = eval_val_score()\n', '        HOOK(circ, ep)\n        val_acc_now = eval_val_score()\n')
sub('    sync_device(dev)\n    t_start = time.perf_counter()\n', '    START()\n    t_start = time.perf_counter()\n')
g = {'__name__': 'patched', '__file__': os.path.join(BPAC, 'reconv_nonskip_adder17.py')}
m = type(sys)('patched')
m.__dict__.update(g)
sys.modules['patched'] = m

per = a.gates // a.depth // a.bw // channels
step = min(a.step, per)
while per % step:
    step -= 1
W = per * channels * a.bw
assert W, 'too few gates'


class Stop(Exception):
    pass


spent, last, curve, m2 = [0.], [0.], [], [2.]


def predict(circ, X):
    ds = sets[0] if X is Xa else sets[1]
    n = m.compute_channel_counts_root(circ, ds, channels, torch.arange(64).view(1, 64, 1)).numpy().T
    return n if digits else (n[1::2] - n[0::2])


def errors(circ, X, Y):
    n = predict(circ, X)
    if digits:
        return 100 * float((n.argmax(0) != Y.argmax(0)).mean()), 0
    bad = (n > 0) != Y
    return 100 * float(bad.any(0).mean()), int(bad.sum())


def used(circ):
    q, c, n = circ.lut.numpy(), circ.anc.numpy(), 0
    live = (np.arange(W) % a.bw) == 0
    for l in range(a.depth - 1, -1, -1):
        A, B = ~np.isin(q[l], (0, 15, 5, 10)), ~np.isin(q[l], (0, 15, 3, 12))
        n += int((live & A & B).sum())
        new = live & A
        if l:
            r = np.flatnonzero(live & B & (c[l] >= len(X)))
            new[r // a.bw * a.bw + c[l][r] - len(X)] = True
        live = new
    return n


def start():
    last[0] = time.process_time()


def hook(circ, ep):
    spent[0] += time.process_time() - last[0]
    done = spent[0] >= a.seconds
    if done or spent[0] >= m2[0]:
        te, tr = errors(circ, Xb, Yt), errors(circ, Xa, Y)
        curve.append([round(spent[0], 1), round(te[0], 2), round(tr[0], 2), used(circ), ep + 1, tr[1]])
        while m2[0] <= spent[0]:
            m2[0] *= 2
        if done:
            raise Stop
    last[0] = time.process_time()


m.HOOK, m.START = hook, start
exec(compile(src, 'reconv_nonskip_adder17.py (copy)', 'exec'), m.__dict__)
Xa, Xb = torch.from_numpy(np.ascontiguousarray(X.T)), torch.from_numpy(np.ascontiguousarray(Xt.T))
y = torch.from_numpy(Y.argmax(0).astype(np.int64)) if digits else torch.zeros(X.shape[1], dtype=torch.int64)
yt = torch.zeros(Xt.shape[1], dtype=torch.int64)
sets = bpac.BitDataset(Xa, y), bpac.BitDataset(Xb, yt)
spec = m.ReconvSpec('x', 'mnist_nonskip' if digits else 'adder17', W, a.depth, a.bw, False, 'exact_eq2', 10 ** 6, a.k, step, a.aig, a.smooth)
Yl = torch.from_numpy(np.ascontiguousarray(Y.T).astype(np.int64))
try:
    m.train_and_eval_reconv_spec(spec, a.seed, sets[0], sets[0], sets[1], None if digits else (Yl, Yl, Yl), torch.device('cpu'))
except Stop:
    pass
e = curve[-1]
print(json.dumps(dict(test=e[1], train=e[2], wrong_bits=e[5], cpu=e[0], slots=W * a.depth, used=e[3], epochs=e[4], curve=[c[:4] for c in curve])))
