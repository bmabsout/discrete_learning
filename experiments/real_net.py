"""
Networks with real weights on exactly the examples and test curves of fast_place.py.

  window   the counterpart of the circuit: the same input bits (place bits included), the same 33 windows, the same
           small network at every window (two hidden layers), votes added up
  cnn      the usual strong network: the 40 numbers behind those bits and one channel that says where, four
           convolutions of width 5 (batch norm, dropout), mean over the places, one linear layer
Two more take the differences between them apart:
  cnn_bits     the cnn on the bits of the circuit instead of the numbers: 112 bits at each of the 40 places, a filter
               stands at its middle and is 0 where it does not fit (as in baselines.good_bits), and the same channel for the place
  window_wide  the window network with windows of 16 numbers instead of 8, so 25 of them, with all bits that fit inside
Six more, on half-mirrored curves only, take apart what is left:
  cnn_bits_plain   cnn_bits without batch norm and dropout
  cnn_bits_2, _1   the first 2 convolutions (strides 1, 2) or the first one alone, instead of 4; they see 9 and 5 numbers, 4 see 33
  window_one       the window network with one hidden layer instead of two
  window_bn        the window network with the batch norm and dropout of the cnn at the same points (weight decay stays 1)
  window_one_wide  window_one with more units and epochs to choose from

Data come from discover_sharing.prepare, which fast_place.main calls, and input_bits.curves, which prepare calls.
`check` runs lines of fast_place.py up to the point where the data are ready and compares every array.

Run from experiments/ (needs torch):
  python real_net.py check
  python real_net.py tune LOG STAGE [NETS] data 50, 14000 examples to learn, judged on the last 2000 of the 16000
  python real_net.py choose LOG [NETS]     the chosen settings
  python real_net.py final LOG FINAL_LOG [NETS]   the chosen settings on all 16000 examples of data 105 and 106, test curves
Without NETS: all of them. Runs that are in the log are not repeated. Every 10 epochs a run keeps its state in LOG.keep; one that was
cut off goes on from there, to the same network.
"""
import argparse
import hashlib
import itertools
import json
import os
import runpy
import sys
import time

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[v] = '1'
sys.path.insert(0, os.getcwd())
from functools import partial
from multiprocessing import get_context

import numpy as np

import discover_sharing as ds
from input_bits import curves, encode, window_bits

EXAMPLES, HELD = 16000, 2000
ENCODING = 'levels:16+slope:16:1,2,3+compare:16:2,3,4'  # the default of fast_place.py
KINDS = ('ordinary', 'half-mirrored')
GRID = {'cnn': dict(width=(64, 128), rate=(.003, .01), epochs=(30, 100)),
        'window': dict(width=(256, 512), rate=(.001, .003), epochs=(30, 100))}
GRID.update(cnn_bits=GRID['cnn'], window_wide=GRID['window'])
# Without batch norm the rates are those of the window network, which has none either. With fewer layers one width is that of
# cnn_bits and the other gives about as many weights as its 4 layers have, or more.
GRID.update(cnn_bits_plain=dict(GRID['cnn'], rate=(.001, .003)), cnn_bits_2=dict(GRID['cnn'], width=(128, 256)),
            cnn_bits_1=dict(GRID['cnn'], width=(128, 512)), window_one=GRID['window'])
# With batch norm the rates are those of the cnn.
GRID.update(window_bn=dict(GRID['window'], rate=(.003, .01)), window_one_wide=dict(GRID['window'], width=(1024, 2048), epochs=(100, 200)))
HALF_ONLY = ('cnn_bits_plain', 'cnn_bits_2', 'cnn_bits_1', 'window_one', 'window_bn', 'window_one_wide')


def kinds(net):
    return KINDS[1:] if net in HALF_ONLY else KINDS


def options(kind, data, window=8):
    return argparse.Namespace(data=data, examples=EXAMPLES, window=window, stride=1, encoding=ENCODING, half_mirrored=kind == 'half-mirrored',
                              shuffled=False, half_shuffled=False, flip=0., place=True)


def load(net, kind, data):
    """(x, y, test x, test y), x: (examples, channels, places)"""
    if net.startswith('window'):
        X, y, Xt, yt = ds.prepare(options(kind, data, 16 if net == 'window_wide' else 8))
        return np.ascontiguousarray(X.transpose(1, 0, 2)), y, np.ascontiguousarray(Xt.transpose(1, 0, 2)), yt
    x, y, xt, yt = curves(EXAMPLES, data)
    if kind == 'half-mirrored':  # as in prepare
        x[:, 20:], xt[:, 20:] = -x[:, 20:], -xt[:, 20:]
    m, s, where = x.mean(), x.std(), np.linspace(-1, 1, 40, dtype=np.float32)
    if net.startswith('cnn_bits'):
        out = []
        for groups in encode(ENCODING, x, (x, xt)):
            full = [np.pad(g, ((0, 0), (0, 0), ((40 - g.shape[2]) // 2, (41 - g.shape[2]) // 2))) for g in groups]
            full = np.concatenate(full).transpose(1, 0, 2).astype(np.float32)
            out.append(np.concatenate([full, np.broadcast_to(where, (len(full), 1, 40))], 1))
        return out[0], y, out[1], yt
    x, xt = (np.stack([(z - m) / s, np.broadcast_to(where, z.shape)], 1) for z in (x, xt))
    return x, y, xt, yt


def make(net, channels, width):
    import torch
    from torch import nn

    class Votes(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(channels, width), nn.ReLU(), *(() if net.startswith('window_one') else (nn.Linear(width, width), nn.ReLU())), nn.Linear(width, 10))

        def forward(self, z):
            return self.net(z.transpose(1, 2)).sum(1) / z.shape[2] ** .5

    class Sum(nn.Module):
        def forward(self, z):
            return z.sum(2) / z.shape[2] ** .5

    if net == 'window_bn':  # convolutions of width 1: the same layer at every window
        hidden = lambda a: (nn.Conv1d(a, width, 1), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(.1))
        return nn.Sequential(*hidden(channels), *hidden(width), Sum(), nn.Dropout(.6), nn.Linear(width, 10))
    if net.startswith('window'):
        return Votes()
    layers, depth = [], {'cnn_bits_1': 1, 'cnn_bits_2': 2}.get(net, 4)
    for l, stride in enumerate((1, 2, 2, 2)[:depth]):
        layers += [nn.Conv1d(width if l else channels, width, 5, stride, 2), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(.1)]
    layers += [nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(.6), nn.Linear(width, 10)]
    return nn.Sequential(*(l for l in layers if net != 'cnn_bits_plain' or not isinstance(l, (nn.BatchNorm1d, nn.Dropout))))


def learn(net, s, seed, x, y, others, keep=None):
    """Error in percent and mean loss on (x, y) and on each of the others, number of weights, seconds"""
    import torch
    torch.set_num_threads(1), torch.manual_seed(seed)
    start, x, y = time.perf_counter(), torch.tensor(x), torch.tensor(y).long()
    m = make(net, x.shape[1], s['width'])
    o = torch.optim.AdamW(m.parameters(), s['rate'], weight_decay=1. if net.startswith('window') else .3)
    steps, step, first = s['epochs'] * -(-len(x) // 100), 0, 0
    if keep and os.path.exists(keep):
        k = torch.load(keep, weights_only=False)  # our own file
        m.load_state_dict(k['m']), o.load_state_dict(k['o']), torch.set_rng_state(k['random'])
        step, first, start = k['step'], k['epoch'], start - k['seconds']
    for epoch in range(first, s['epochs']):
        for i in torch.randperm(len(x)).split(100):
            f, step = step / steps, step + 1
            for g in o.param_groups:
                g['lr'] = s['rate'] * min(1, f / .05 + .01) * (.5 + .5 * np.cos(np.pi * f))
            o.zero_grad()
            torch.nn.functional.cross_entropy(m(x[i].float()), y[i]).backward()
            o.step()
        if keep and epoch % 10 == 9:
            torch.save(dict(m=m.state_dict(), o=o.state_dict(), random=torch.get_rng_state(), step=step, epoch=epoch + 1, seconds=time.perf_counter() - start), keep + '.new')
            os.replace(keep + '.new', keep)
    m.eval()
    out = []
    with torch.no_grad():
        for u, v in [(x, y), *others]:
            u, v = torch.as_tensor(u), torch.as_tensor(v).long()
            z = torch.cat([m(p.float()) for p in u.split(500)])
            out.append((100 * float((z.argmax(1) != v).double().mean()), float(torch.nn.functional.cross_entropy(z, v))))
    return out, sum(p.numel() for p in m.parameters()), time.perf_counter() - start


def run(job, folder=None):
    keep = folder and os.path.join(folder, hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16])
    x, y, xt, yt = load(job['net'], job['kind'], job['data'])
    if job['mode'] == 'tune':  # the test curves are not looked at
        x, y, xt, yt = x[:-HELD], y[:-HELD], x[-HELD:], y[-HELD:]
    ((train, loss), (other, other_loss)), weights, seconds = learn(job['net'], job, job['seed'], x, y, [(xt, yt)], keep)
    return job, dict(train=train, train_loss=loss, error=other, loss=other_loss, weights=weights, seconds=round(seconds))


def read(log):
    if not os.path.exists(log):
        return []
    with open(log) as f:
        return [json.loads(l) for l in f]


def run_all(jobs, log):
    done = [r['job'] for r in read(log)]
    jobs = [j for j in jobs if j not in done]
    jobs.sort(key=lambda j: -j['width'] * j['epochs'])
    folder = log + '.keep'
    os.makedirs(folder, exist_ok=True)
    print(len(jobs), 'to do', len(os.listdir(folder)), 'kept', flush=True)
    with get_context('spawn').Pool(4, maxtasksperchild=1) as p:
        for job, result in p.imap_unordered(partial(run, folder=folder), jobs, chunksize=1):
            with open(log, 'a') as f:
                f.write(json.dumps(dict(job=job, result=result)) + '\n')
            print(json.dumps(job), json.dumps(result), flush=True)


def settings(net):
    return [dict(zip(GRID[net], v)) for v in itertools.product(*GRID[net].values())]


def ranked(log, net, kind, seeds):
    """Settings that have all these seeds, best first: mean error on the held examples, ties by their mean loss"""
    rows = [r for r in read(log) if (r['job']['net'], r['job']['kind']) == (net, kind)]
    out = []
    for s in settings(net):
        r = [q['result'] for q in rows if q['job']['seed'] in seeds and all(q['job'][k] == v for k, v in s.items())]
        if len(r) == len(seeds):
            out.append((np.mean([q['error'] for q in r]), np.mean([q['loss'] for q in r]), s, [q['error'] for q in r]))
    return sorted(out, key=lambda t: t[:2])


def tune(log, stage, *nets):
    """Stage 1: every setting with seed 1. Stage 2: the best three of each net and kind with seed 2"""
    job = lambda net, kind, s, seed: dict(mode='tune', net=net, kind=kind, data=50, **s, seed=seed)
    pairs = [(n, k) for n in nets or GRID for k in kinds(n)]
    if stage == '1':
        return run_all([job(n, k, s, 1) for n, k in pairs for s in settings(n)], log)
    assert all(len(ranked(log, n, k, [1])) == len(settings(n)) for n, k in pairs), 'stage 1 is not complete'
    run_all([job(n, k, t[2], 2) for n, k in pairs for t in ranked(log, n, k, [1])[:3]], log)


def choose(log, *nets):
    best = {}
    for net in nets or GRID:
        for kind in kinds(net):
            rows = ranked(log, net, kind, [1, 2])
            best[net, kind] = rows[0][2]
            print(net, kind, 'chosen', rows[0][2])
            for e, l, s, single in rows + [t for t in ranked(log, net, kind, [1]) if t[2] not in [r[2] for r in rows]]:
                print(f'   {e:.3f}  loss {l:.4f}  {s}  {single}')
    return best


def final(log, out, *nets):
    best = choose(log, *nets)
    run_all([dict(mode='final', net=n, kind=k, data=d, **s, seed=seed) for (n, k), s in best.items() for d in (105, 106) for seed in (1, 2)], out)


def check():
    sha = lambda *a: hashlib.sha256(b''.join(np.ascontiguousarray(z).tobytes() for z in a)).hexdigest()[:16]
    prepare = ds.prepare

    class Ready(Exception):
        pass

    def stop(a):
        raise Ready(prepare(a))
    for data in (50, 105, 106):
        for kind in KINDS:
            # what fast_place.py itself gets for the line of the batch list
            line = f'fast_place.py learn --data {data} --examples {EXAMPLES} --gates 8192 --batch 4096 --seconds 6000' + ' --half-mirrored' * (kind == 'half-mirrored') + ' --seeds 1'
            old, sys.argv, ds.prepare = sys.argv, line.split(), stop
            try:
                runpy.run_path('fast_place.py', run_name='__main__')
                raise AssertionError('fast_place.py did not ask for data')
            except Ready as r:
                X, y, Xt, yt = r.args[0]
            finally:
                sys.argv, ds.prepare = old, prepare
            w, v, wt, vt = load('window', kind, data)
            assert w.shape[0] == EXAMPLES and wt.shape[0] == 2000
            assert (w.transpose(1, 0, 2) == X).all() and (wt.transpose(1, 0, 2) == Xt).all() and (v == y).all() and (vt == yt).all()
            # the numbers of the cnn, example by example: their bits are the bits of the circuit
            u, v, ut, vt = load('cnn', kind, data)
            assert (v == y).all() and (vt == yt).all()
            raw, _, rawt, _ = curves(EXAMPLES, data)
            for z in (raw, rawt):
                z[:, 20:] *= -1 if kind == 'half-mirrored' else 1
            m, s = raw.mean(), raw.std()
            assert (u[:, 0] == (raw - m) / s).all() and (ut[:, 0] == (rawt - m) / s).all()
            for g, B in zip(encode(ENCODING, raw, (raw, rawt)), (X, Xt)):
                b, P = window_bits(g, 8, 1)
                assert (b.reshape(len(b), -1, P) == B[:len(b)]).all() and len(B) == len(b) + P - 1
            # cnn_bits: cut into windows of 8, its channels are the bits of the circuit, and the place is that of the cnn
            u8, v, u8t, vt = load('cnn_bits', kind, data)
            assert (v == y).all() and (vt == yt).all()
            for z, B, c in zip((u8, u8t), (X, Xt), (u, ut)):
                groups, k = [], 0
                for width, n in ((1, 16), (2, 16), (4, 16), (6, 16), (3, 16), (4, 16), (5, 16)):  # levels, slopes, comparisons
                    left = (width - 1) // 2
                    g = z[:, k:k + n].transpose(1, 0, 2)
                    assert not g[:, :, :left].any() and not g[:, :, left + 41 - width:].any()
                    groups.append(g[:, :, left:left + 41 - width])
                    k += n
                b, P = window_bits(groups, 8, 1)
                assert (b.reshape(len(b), -1, P) == B[:-(P - 1)]).all() and z.shape[1] == k + 1 and (z[:, k] == c[:, 1]).all()
            # window_wide: fast_place.py's data with --window 16.
            sys.argv, ds.prepare = line.split() + ['--window', '16'], stop
            try:
                runpy.run_path('fast_place.py', run_name='__main__')
                raise AssertionError('fast_place.py did not ask for data')
            except Ready as r:
                X16, y16, Xt16, yt16 = r.args[0]
            finally:
                sys.argv, ds.prepare = old, prepare
            w, v, wt, vt = load('window_wide', kind, data)
            assert (w.transpose(1, 0, 2) == X16).all() and (wt.transpose(1, 0, 2) == Xt16).all()
            assert all((q == y).all() for q in (v, y16)) and all((q == yt).all() for q in (vt, yt16))
            print(f'  cnn_bits {u8.shape[1:]}, window_wide {w.shape[1:]}: the same bits | {sha(u8)} {sha(u8t)} | {sha(X16)} {sha(Xt16)}', flush=True)
            print(f'data {data} {kind}: {X.shape[0]} bits at {X.shape[2]} windows, {X.shape[1]} + {Xt.shape[1]} curves, the same as in fast_place.py | bits {sha(X)} classes {sha(y)} test bits {sha(Xt)} test classes {sha(yt)} | held classes {np.bincount(y[-HELD:], minlength=10).tolist()}', flush=True)
    for net in GRID:  # the same seed gives the same network; the network learns
        x, y, xt, yt = load(net, kinds(net)[0], 50)
        base = net if net not in HALF_ONLY else 'window' if net.startswith('window') else 'cnn_bits'
        assert base == net or all((p == q).all() for p, q in zip((x, y, xt, yt), load(base, kinds(net)[0], 50)))
        s = dict(width=32, rate=.003, epochs=10 if net in HALF_ONLY else 3)  # those start slowly
        a, b = (learn(net, s, 1, x[:3000], y[:3000], [(x[-HELD:], y[-HELD:])])[0] for _ in range(2))
        assert a == b and a[0][0] < 80, (a, b)  # guessing: 90
        print(net, s['epochs'], 'short epochs, twice the same:', a)


if __name__ == '__main__':
    mode, *rest = sys.argv[1:]
    {'check': check, 'tune': tune, 'choose': choose, 'final': final}[mode](*rest)
