"""python judge.py OUT : means over worlds and paired differences with 95 % intervals (worlds drawn anew 10000 times)"""
import json, glob, sys, numpy as np
B=[json.loads(l) for f in glob.glob(sys.argv[1]+'/[abn]*.txt') for l in open(f)]; D={tuple(r['job']):r for r in B}; W=sorted({r['job'][2] for r in B},key=int); g=np.random.default_rng(0); s=lambda r:r.get('vote',r['one'])
M=['true','E','EP','Estrict','P','Prand','Ebits','Pbits','P3free','E0','n:gate=1']
for p in ('3','10'):
    for q in ('0','.01','.03'):
        print(f'\n{p} pairs, wrong cells {q}')
        for m in M:
            v=[D[p,q,w,m] for w in W if (p,q,w,m) in D]
            if v: print(f"  {m:9s} N={len(v)} {np.mean([s(r) for r in v]):.3f} | bits 0/1/2: "+' '.join('%.2f'%np.mean([s(r) for r in v if r['k']==k]) for k in (0,1,2) if any(r['k']==k for r in v))+f" | single table {np.mean([r['one'] for r in v]):.3f} | right number of bits {sum(r['bits']==r['k'] for r in v)}"+(f" | proved {sum(r['proved'] for r in v)}, median {np.median([r['sec'] for r in v]):.2f} s" if 'proved' in v[0] else '')+(f" | grids with only seen rows {np.mean([r['seen'] for r in v]):.3f}" if m=='true' else '')+(f" | ties in {sum(r.get('ties',1)>1 for r in v)}, two differ {np.mean([r['tdiff'] for r in v if r.get('ties',1)>1] or [0]):.3f}" if m=='E' else ''))
        for a,b in (('E','P'),('E','Prand'),('P','Prand'),('EP','E'),('EP','Prand'),('Ebits','E'),('E','E0'),('Pbits','P3free'),('E','n:gate=1')):
            d=np.array([s(D[p,q,w,a])-s(D[p,q,w,b]) for w in W if (p,q,w,a) in D and (p,q,w,b) in D])
            if len(d): m=d[g.integers(0,len(d),(10000,len(d)))].mean(1); print(f"    {a} - {b}: {d.mean():+.3f} [{np.quantile(m,.025):+.3f}, {np.quantile(m,.975):+.3f}]")
v=[json.loads(l) for f in glob.glob(sys.argv[1]+'/long*.txt') for l in open(f)]
if v: print('\nneural automaton, 200 s, 10 clean pairs: N=%d %.3f'%(len(v),np.mean([r['one'] for r in v])))
