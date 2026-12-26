# Analysis fixed before the runs. Points gap = circuit error - network error; ratio = circuit / network. Same 10000 test curves.
import numpy as np, os, glob
S = '/tmp/claude-0/s/607723814317/scratchpad'; N = (8000, 16000, 32000)
wrong = {}
for d in (7, 98):
    for k in ('ordinary', 'half_mirrored'):
        for n in N:
            z = np.load(f'{S}/circuits_fast_pool/{k}_data{d}_pool32000_tests10000_examples{n}_gates16384_seed1.npz')
            wrong['circuit', d, k, n] = (z['said'] != z['test'])[None].astype(float)
            for net in ('cnn', 'window'):
                f = sorted(glob.glob(f'{S}/answers_net/{net}_{k}_data{d}_examples{n}_seed*.npz'))
                if f:
                    q = [np.load(p) for p in f]
                    assert all((p['test'] == z['test']).all() for p in q)
                    wrong[net, d, k, n] = np.stack([p['said'] != p['test'] for p in q]).astype(float)
se = lambda v: 100 * v.std(ddof=1) / len(v) ** .5
for net in ('cnn', 'window'):
    changes = {}
    for k in ('ordinary', 'half_mirrored'):
        for d in (7, 98):
            if any((net, d, k, n) not in wrong for n in N): continue
            w, c = ({n: wrong[m, d, k, n].mean(0) for n in N} for m in (net, 'circuit'))
            print(f'{net} {k} data {d}: single', {n: [round(100 * float(v), 2) for v in wrong[net, d, k, n].mean(1)] for n in N})
            print('   network ', *(f'{100*w[n].mean():.2f}' for n in N), '| circuit', *(f'{100*c[n].mean():.2f}' for n in N))
            print('   fall per doubling, network', *(f'{100*(w[a]-w[b]).mean():+.2f} +- {se(w[a]-w[b]):.2f}' for a, b in zip(N, N[1:])), '| kept share', *(f'{w[b].mean()/w[a].mean():.2f}' for a, b in zip(N, N[1:])))
            print('   gap', *(f'{100*(c[n]-w[n]).mean():+.2f} +- {se(c[n]-w[n]):.2f}' for n in N), '| ratio', *(f'{c[n].mean()/w[n].mean():.2f}' for n in N))
            for s, v in enumerate(zip(*(wrong[net, d, k, n] for n in N)), 1):
                print(f'   seed {s}: only circuit wrong / only network wrong', *(f'{int(((c[n]>v[i]).sum()))}/{int((c[n]<v[i]).sum())}' for i, n in enumerate(N)))
            x = (c[32000] - w[32000]) - (c[8000] - w[8000])
            changes[k, d] = 100 * x.mean(), se(x), np.log(c[32000].mean() / w[32000].mean()) - np.log(c[8000].mean() / w[8000].mean())
            print(f'   change of the gap 8000 to 32000: {100*x.mean():+.2f} +- {se(x):.2f}, of log ratio {changes[k, d][2]:+.2f}')
    if changes:
        v = np.array(list(changes.values()))
        print(f'{net}: mean change of the gap {v[:,0].mean():+.2f} +- {(v[:,1]**2).sum()**.5/len(v):.2f}, same sign {len(set(np.sign(v[:,0])))==1}; log ratio {v[:,2].mean():+.2f}, same sign {len(set(np.sign(v[:,2])))==1}')
