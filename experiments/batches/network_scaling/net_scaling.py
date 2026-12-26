"""
The networks of real_net.py on the data of batches/fast_place_pool.txt: 8000, 16000, 32000 examples of one pool, the
same 10000 test curves. make() and the training are those of real_net.py; new are the pool, the held examples and the saved answers.
  python net_scaling.py check | time | tune LOG | final LOG FINAL_LOG SEED... | choose LOG
Tuning: data 7, learn on the first E examples of the pool (32000: on the first 28000), judged on the last 4000 of the pool. No test curves.
"""
import argparse, hashlib, json, os, sys, time
from functools import partial
from multiprocessing import get_context
import numpy as np
import real_net as rn
import discover_sharing as ds
from input_bits import curves
S = '/tmp/claude-0/s/607723814317/scratchpad'
POOL, TESTS, HELD, SIZES, KINDS = 32000, 10000, 4000, (8000, 16000, 32000), rn.KINDS
RATES = {'cnn': (.003, .01), 'window': (.001, .003)}
WIDTH = {'cnn': 128, 'window': 512}


def options(kind, data, n):
    a = rn.options(kind, data)
    a.examples, a.pool, a.tests = n, POOL, TESTS
    return a


def load(net, kind, data, n):
    if net == 'window':
        X, y, Xt, yt = ds.prepare(options(kind, data, n))
        return np.ascontiguousarray(X.transpose(1, 0, 2)), y, np.ascontiguousarray(Xt.transpose(1, 0, 2)), yt
    x, y, xt, yt = curves(n, data, POOL, TESTS)
    if kind == 'half-mirrored':
        x[:, 20:], xt[:, 20:] = -x[:, 20:], -xt[:, 20:]
    m, s, where = x.mean(), x.std(), np.linspace(-1, 1, 40, dtype=np.float32)
    x, xt = (np.stack([(z - m) / s, np.broadcast_to(where, z.shape)], 1) for z in (x, xt))
    return x, y, xt, yt


def learn(net, s, seed, x, y, xt, yt, keep=None, stop=None):
    """as real_net.learn, but returns the answers on xt too"""
    import torch
    torch.set_num_threads(1), torch.manual_seed(seed)
    start, x, y = time.process_time(), torch.tensor(x), torch.tensor(y).long()
    m = rn.make(net, x.shape[1], s['width'])
    o = torch.optim.AdamW(m.parameters(), s['rate'], weight_decay=1. if net == 'window' else .3)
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
        if keep and epoch % 5 == 4:
            torch.save(dict(m=m.state_dict(), o=o.state_dict(), random=torch.get_rng_state(), step=step, epoch=epoch + 1, seconds=time.process_time() - start), keep + '.new')
            os.replace(keep + '.new', keep)
        if stop is not None and epoch + 1 == stop:
            return None
    seconds = time.process_time() - start
    m.eval()
    out = []
    with torch.no_grad():
        for u, v in ((x, y), (xt, yt)):
            u, v = torch.as_tensor(u), torch.as_tensor(v).long()
            z = torch.cat([m(p.float()) for p in u.split(500)])
            out.append((100 * float((z.argmax(1) != v).double().mean()), float(torch.nn.functional.cross_entropy(z, v)), z.argmax(1).numpy().astype(np.uint8)))
    return out, sum(p.numel() for p in m.parameters()), seconds


def run(job, folder):
    name = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
    n = job['examples']
    if job['mode'] == 'tune':
        x, y, _, _ = load(job['net'], job['kind'], 7, POOL)  # scale and thresholds from the pool, no classes involved
        n = min(n, POOL - HELD)
        x, y, xt, yt = x[:n].copy(), y[:n], x[-HELD:].copy(), y[-HELD:]
    else:
        x, y, xt, yt = load(job['net'], job['kind'], job['data'], n)
    ((train, loss, _), (other, other_loss, said)), weights, seconds = learn(job['net'], job, job['seed'], x, y, xt, yt, os.path.join(folder, name))
    if job['mode'] == 'final':
        os.makedirs(S + '/answers_net', exist_ok=True)
        np.savez_compressed(f"{S}/answers_net/{job['net']}_{job['kind'].replace('-', '_')}_data{job['data']}_examples{n}_seed{job['seed']}.npz", said=said, test=yt.astype(np.uint8))
    return job, dict(train=train, train_loss=loss, error=other, loss=other_loss, weights=weights, seconds=round(seconds))


def run_all(jobs, log):
    done = [r['job'] for r in rn.read(log)]
    jobs = [j for j in jobs if j not in done]
    cost = lambda j: (2.5 if j['net'] == 'window' else 1) * j['examples'] * j['epochs']
    jobs.sort(key=lambda j: -cost(j))
    folder = log + '.keep'
    os.makedirs(folder, exist_ok=True)
    print(len(jobs), 'to do', flush=True)
    with get_context('spawn').Pool(4, maxtasksperchild=1) as p:
        for job, result in p.imap_unordered(partial(run, folder=folder), jobs, chunksize=1):
            with open(log, 'a') as f:
                f.write(json.dumps(dict(job=job, result=result)) + '\n')
            print(time.strftime('%H:%M'), json.dumps(job), json.dumps(result), flush=True)


def check():
    sha = lambda *a: hashlib.sha256(b''.join(np.ascontiguousarray(z).tobytes() for z in a)).hexdigest()[:16]
    for data in (7, 98):
        for kind in KINDS:
            tests = []
            for n in SIZES:
                X, y, Xt, yt = ds.prepare(options(kind, data, n))
                print(data, kind, n, 'bits', X.shape, sha(X), 'classes', sha(y), 'test bits', sha(Xt), 'test classes', sha(yt), flush=True)
                z = np.load(f"{S}/circuits_fast_pool/{kind.replace('-', '_')}_data{data}_pool32000_tests10000_examples{n}_gates16384_seed1.npz")
                assert (z['test'] == yt).all()
                u, v, ut, vt = load('cnn', kind, data, n)
                assert (v == y).all() and (vt == yt).all()
                raw, _, rawt, _ = curves(n, data, POOL, TESTS)
                for q in (raw, rawt):
                    q[:, 20:] *= -1 if kind == 'half-mirrored' else 1
                assert (u[:, 0] == (raw - raw.mean()) / raw.std()).all() and (ut[:, 0] == (rawt - raw.mean()) / raw.std()).all()
                tests.append((sha(rawt), sha(yt)))
                if n < POOL:  # the smaller sets are the start of the larger one
                    big, bigy, _, _ = curves(POOL, data, POOL, TESTS)
                    big[:, 20:] *= -1 if kind == 'half-mirrored' else 1
                    assert (big[:n] == raw).all() and (bigy[:n] == y).all()
            assert len(set(tests)) == 1
    for net in RATES:  # the same training as real_net.learn, and a run cut off goes on to the same network
        x, y, xt, yt = load(net, KINDS[0], 7, 8000)
        x, y, xt, yt = x[:2000], y[:2000], xt[:1000], yt[:1000]
        s = dict(width=32, rate=.003, epochs=10)
        old = rn.learn(net, s, 1, x, y, [(xt, yt)])[0]
        new = learn(net, s, 1, x, y, xt, yt)[0]
        keep = f'{S}/net/keep_test'
        if os.path.exists(keep): os.remove(keep)
        learn(net, s, 1, x, y, xt, yt, keep, stop=5)
        cont = learn(net, s, 1, x, y, xt, yt, keep)[0]
        assert [o[:2] for o in new] == old == [o[:2] for o in cont] and (new[1][2] == cont[1][2]).all(), (old, new, cont)
        print(net, 'same as real_net.learn, continued run the same', old)


def one_time(net):
    x, y, xt, yt = load(net, KINDS[0], 7, 8000)
    t = time.time(); learn(net, dict(width=WIDTH[net], rate=.003, epochs=2), 1, x, y, xt[:500], yt[:500])
    return net, round((time.time() - t) / 2, 1), 'seconds per epoch of 8000, wall'


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check()
    elif sys.argv[1] == 'time':
        with get_context('spawn').Pool(4) as p:
            print(p.map(one_time, ['cnn', 'cnn', 'window', 'window']))
LAST = {8000: 480, 16000: 240, 32000: 120}  # longest: the same number of updates (38400) for every size
CELLS = [(net, kind, n) for net in RATES for kind in KINDS for n in SIZES]


def tried(log, cell):
    """{(epochs, rate): result} of one network, kind and size"""
    return {(r['job']['epochs'], r['job']['rate']): r['result'] for r in rn.read(log) if (r['job']['net'], r['job']['kind'], r['job']['examples']) == cell}


def wanted(log):
    """The next tuning runs. Both rates with 30 and 60 epochs; the best rate of the longest length goes on, twice as long, until that lowers the held error by less than .1"""
    jobs = []
    for cell in CELLS:
        t = tried(log, cell)
        todo = [(e, r) for e in (30, 60) for r in RATES[cell[0]] if (e, r) not in t]
        if not todo:
            best = lambda e: min((v['error'], v['loss'], r) for (q, r), v in t.items() if q == e)
            e = max(q for q, _ in t)
            if best(e)[0] <= best(e // 2)[0] - .1 + 1e-9 and 2 * e <= LAST[cell[2]]:
                todo = [(2 * e, best(e)[2])]
        jobs += [dict(mode='tune', net=cell[0], kind=cell[1], examples=cell[2], width=WIDTH[cell[0]], epochs=e, rate=r, seed=1) for e, r in todo]
    return jobs


def chosen(log, cell):
    return min((v['error'], v['loss'], e, r) for (e, r), v in tried(log, cell).items())


def go(log, out):
    begin = log + '.begin'
    if not os.path.exists(begin):
        open(begin, 'w').write(str(time.time()))
    begin = float(open(begin).read())
    while jobs := wanted(log):
        run_all(jobs, log)
    for cell in CELLS:
        print(*cell, 'chosen (held error, loss, epochs, rate)', chosen(log, cell), flush=True)
    finals = lambda *seeds: [dict(mode='final', net=n, kind=k, data=d, examples=m, width=WIDTH[n], epochs=chosen(log, (n, k, m))[2], rate=chosen(log, (n, k, m))[3], seed=s)
                             for n, k, m in CELLS for d in (7, 98) for s in seeds]
    run_all(finals(1, 2), out)
    third = sum(r['result']['seconds'] for r in rn.read(out) if r['job']['seed'] < 3) / 2 / 4 * 1.15
    hours = (time.time() - begin + third) / 3600
    started = any(r['job']['seed'] == 3 for r in rn.read(out))
    print(f'with a third seed: {hours:.1f} h', flush=True)
    if hours <= 8 or started:
        run_all(finals(3), out)
    print('finished', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'go':
        go(*sys.argv[2:])
