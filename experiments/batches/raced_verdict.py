"""python raced_verdict.py LOG [number of runs that must be there] ; the registered rule of zones_raced_174_185.txt"""
import re, sys
import numpy as np
from collections import defaultdict
from scipy.stats import t as student
T = ('one', 'border', 'aba', 'three', 'detail')

def whole(true, found):
    """no true region (named by its letter, also where it occurs twice) is spread over two zones; joined regions are allowed"""
    return all(len({f for t, f in zip(true, found) if t == r}) == 1 for r in set(true))

def read(name):
    R = defaultdict(dict)
    for l in open(name):
        b = l.rstrip('\n').split(' || ')[1].split(' | ')
        w, e = b[0].split(), b[2].split()
        g = lambda k: float(re.search(k + r' (-?[\d.]+)', b[1])[1])
        ev = b[3:-1]
        races = [(m[1], x.split(' race ')[1].split()[0]) for x in ev for m in [re.search(r' \+- [\d.]+ (YES|no) ', x)] if ' race ' in x and m]
        divided = len(set(e[3])) > 1 or any(len(set(re.search(r'\b([A-E]{33})\b', x)[1])) > 1 for x in ev if ' race ' not in x)
        r = R[w[0], w[1]]
        assert (int(w[3]), int(w[5])) not in r
        r[int(w[3]), int(w[5])] = dict(paid=g('paid'), test=g('test'), zones=int(g('zones')), true=e[1], end=e[3], divided=divided, races=races,
            left=sum(x.endswith('left') for x in ev), started=int(g('races')) if w[1] == 'zones_raced' else 0, time=float(re.search(r'of (\d+) s', b[-1])[1]))
    return R

if __name__ == '__main__':
    assert whole('AABBAA', 'AABBAA') and whole('AABBCC', 'AABBAA') and not whole('AABBAA', 'AABBCC') and not whole('AABBCC', 'AABACC') and whole('AABB', 'AAAA')
    R = read(sys.argv[1]); n = sum(len(r) for r in R.values()); must = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    assert n == must, f'{n} runs, not {must}'
    D = sorted(R['one', 'zones_raced']); N = len(D)
    assert all(sorted(R[t, m]) == D for t in T for m in ('zones_raced', 'zones_online'))
    diff = lambda t, k: np.array([R[t, 'zones_raced'][d][k] - R[t, 'zones_online'][d][k] for d in D])
    one = sum(R['one', 'zones_raced'][d]['divided'] for d in D)
    three = sum(R['three', 'zones_raced'][d]['zones'] == 3 for d in D)
    e = diff('three', 'test'); bound = e.mean() + student.ppf(.95, N - 1) * e.std(ddof=1) / N ** .5
    worst = max((diff(t, 'paid').mean(), t) for t in T)
    won = [(t, d, whole(R[t, 'zones_raced'][d]['true'], z), z) for t in T for d in D for v, z in R[t, 'zones_raced'][d]['races'] if v == 'YES']
    ok = sum(w[2] for w in won)
    c = [one <= 1, three >= 5 and bound < 0, worst[0] <= 10, len(won) > 0 and ok >= .8 * len(won)]
    print(f'(1) one divided in {one} of {N}: {c[0]}\n(2) three with three zones {three} of {N}, test error {e.mean():+.2f} sd {e.std(ddof=1):.2f} bound {bound:+.2f}: {c[1]}\n(3) largest mean extra cost {worst[0]:+.1f} nats on {worst[1]}: {c[2]}\n(4) races won {len(won)}, sound {ok}: {c[3]}\nALL FOUR: {all(c)}')
    for w in won:
        print('   won', *w, 'true', R[w[0], 'zones_raced'][w[1]]['true'])
    for t in T:
        for m in ('zones_online', 'zones_raced'):
            r = [R[t, m][d] for d in D]; x = [v for q in r for v, _ in q['races']]
            print(f"{t:7}{m:13} paid {np.mean([q['paid'] for q in r]):.0f} test {np.mean([q['test'] for q in r]):.2f} exact {sum(q['end'] == q['true'] for q in r)} zones {[q['zones'] for q in r]} started {sum(q['started'] for q in r)} won {x.count('YES')} lost {x.count('no')} left {sum(q['left'] for q in r)} time {np.mean([q['time'] for q in r]):.0f}")
        print(f"       raced - online: nats {diff(t, 'paid').mean():+.1f} sd {diff(t, 'paid').std(ddof=1):.1f}, test {diff(t, 'test').mean():+.2f} sd {diff(t, 'test').std(ddof=1):.2f}")
