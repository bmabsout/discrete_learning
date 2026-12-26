# place2048.py: sharp2048.py with the place as 32 more input bits, the same for every curve, half-mirrored curves
# usage: place2048.py check | folds | final. Each call runs or resumes the first four unfinished runs
# As discover_sharing.py --place with --window 8 --stride 1: bit t says that the window is at position t+1 or later (33 positions).
# Here the window of place i starts at i-4, as good_bits puts a filter at its middle: bit t of place i is i-4 > t
import sys
import numpy as np, anneal as a, baselines as b
from edge import G
S=a.S; log=S+'log/place2048.jsonl'
where=(np.arange(40)-4>np.arange(32)[:,None]).astype(np.float32).ravel()
good,plain=b.good_bits,b.run
def run(job):
    if job['inputs']!='good+place': return plain(job)
    b.good_bits=lambda x,o: [np.hstack([z,np.broadcast_to(where,(len(z),len(where)))]).astype(np.float32) for z in good(x,o)]
    try: return {**plain({**job,'inputs':'good'}),'inputs':job['inputs']}
    finally: b.good_bits=good
b.run=run
J=lambda s,*k,**q: {**a.J(s,*k,**q),'inputs':'good+place'}
s={**G(2048,[32000,16000],32000,.6),'sharp':4.}
jobs={'folds':[J(s,fold=f) for f in (0,1,2)],'final':[J(s,d,-1,k) for k in (1,2,3) for d in (50,53)]}
if __name__=='__main__':
    if sys.argv[1]=='check':
        t={**G(20,[400,200],600,.6),'sharp':4.}; a.go([J(t),a.J(t)],S+'ck/place_test.jsonl')
    else:
        done={b.key(r) for r in b.read(log)}; todo=[j for j in jobs[sys.argv[1]] if b.key(j) not in done]
        print(len(todo),'left',s,flush=True); a.go(todo[:4],log)
