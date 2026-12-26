import json,sys,collections,numpy as np
R=[json.loads(l) for f in sys.argv[1:] for l in open(f)]; T={tuple(r['job'][:3]):r for r in R if r['job'][3]=='true'}; G=collections.defaultdict(list)
for r in R: G[(int(r['job'][0]),float(r['job'][1]),r['job'][3])].append(r)
for k,v in sorted(G.items()):
    b=[np.mean([x.get('vote',x['one']) for x in v if x['k']==j]) for j in (0,1,2)]; t=[T.get(tuple(x['job'][:3])) for x in v]
    print(f"{k[0]:2d} pairs {k[1]:.0%} {k[2]:28s} N={len(v)} vote {np.mean([x.get('vote',x['one']) for x in v]):.3f} one {np.mean([x['one'] for x in v]):.3f} | by bits {b[0]:.2f} {b[1]:.2f} {b[2]:.2f} | bits right {sum(x['bits']==x['k'] for x in v)} net {np.mean([x['net'] for x in v]):.1f}"+(f" net>=true {sum(x['net']>=y['net']-.02 for x,y in zip(v,t))}" if all(t) else '')+(f" proved {sum(x['proved'] for x in v)} whole {sum(x.get('whole',0) for x in v)} median sec {np.median([x['sec'] for x in v]):.2f}" if 'proved' in v[0] else '')+(f" seen {np.mean([x['seen'] for x in v]):.3f}" if 'seen' in v[0] else ''))
