"""Mean over the seeds of every setting in the logs. Usage: mean.py LOG..."""
import json, re, sys
D = {}
for f in sys.argv[1:]:
    for x in open(f):
        c, o = x.rstrip('\n').split(' || ', 1)
        c = re.sub(r'  +', ' ', re.sub(r' --seed \d+', '', c)).replace('mixed3.py', 'mixed2.py').strip()
        D.setdefault(c, []).append(json.loads(o))
for c, r in sorted(D.items(), key=lambda t: (t[0].split()[:4], sum(x['test'] for x in t[1]) / len(t[1]))):
    m = lambda k: sum(x[k] for x in r) / len(r)
    print(f"{m('test'):6.2f} tr {m('train'):6.2f} cpu {m('cpu'):5.0f} used {m('used'):6.0f} n {len(r)} [{' '.join(str(x['test']) for x in r)}] {c}")
