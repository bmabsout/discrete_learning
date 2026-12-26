"""python verdict2.py LOG LIST: the two claims on C. The one-sided 95 % t quantiles are for 3 and 7 degrees of freedom."""
import re
import sys

T, M = 'one border three aba detail strange random'.split(), 'C zones D told'.split()
runs, seen = {}, []
for line in open(sys.argv[1]):
    command, out = line.split(' || ', 1)
    m = 'C' if 'strange_predict' in command else 'D' if 'strange_judge' in command else re.search(r'--method (\w+)', command)[1]
    if m not in M:
        continue
    seen.append(command.strip())
    key = re.search(r'--task (\w+)', command)[1], m, int(re.search(r'--data (\d+)', command)[1])
    assert key not in runs
    found, true = (re.search(name + r' +([A-Z]{33})', out) for name in ('/ zones', '/ true'))
    runs[key] = float(re.search(r'test ([\d.]+)%', out)[1]), found and found[1], true and true[1], int(re.search(r'processor (\d+) s in all', out)[1])
want = [w.strip() for w in open(sys.argv[2])]
if len(sys.argv) < 4:  # a fourth argument: only a try of this program on another log
    assert sorted(want) == sorted(seen), f'{len(seen)} runs of {len(want)}'
data = sorted({d for _, _, d in runs})
n, mean = len(data), lambda x: sum(x) / len(x)
sd = lambda x: (sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1)) ** .5
print('data', data, '\ntask    ' + ''.join(f'{m:>8}' for m in M))
for t in T:
    print(f'{t:8}' + ''.join(f'{mean([runs[t, m, d][0] for d in data]):8.2f}' for m in M), '  ' + ' | '.join(m + ' ' + ' '.join(f'{runs[t, m, d][0]:.1f}' for d in data) for m in M))
print('mean    ' + ''.join(f'{mean([runs[t, m, d][0] for d in data for t in T]):8.2f}' for m in M))
for m in M[1:]:
    x = [mean([runs[t, 'C', d][0] - runs[t, m, d][0] for t in T]) for d in data]
    bound = mean(x) + {4: 2.353, 8: 1.895}[n] * sd(x) / n ** .5
    print(f'C - {m}: {mean(x):+.3f}, by data', ' '.join(f'{v:+.2f}' for v in x), f'sd {sd(x):.2f}, upper bound {bound:+.3f}' + (f'\nCLAIM (a) C errs less than zones: {"HELD" if bound < 0 else "NOT HELD"}' if m == 'zones' else ' (reported only)'))
for m in 'C', 'D', 'zones':
    exact = {t: sum(runs[t, m, d][1] == runs[t, m, d][2] for d in data) for t in T}
    print(m, 'regions exact, of', n, exact)
    if m == 'C':
        divided, third = n - exact['one'], exact['three']
worse = {t: mean([runs[t, 'C', d][0] - runs[t, 'zones', d][0] for d in data]) for t in T}
parts = divided <= 1, third >= 6, max(worse.values()) <= 1 + 1e-9
print(f'(b1) one divided {divided} (at most 1): {parts[0]}; (b2) three exact {third} (at least 6): {parts[1]}; (b3) C - zones by task ' + ' '.join(f'{t} {v:+.2f}' for t, v in worse.items()) + f' (at most 1): {parts[2]}')
print('CLAIM (b) C is safe:', 'HELD' if all(parts) else 'NOT HELD')
print('processor time', {m: round(mean([runs[t, m, d][3] for t in T for d in data])) for m in M})
