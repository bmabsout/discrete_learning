# sharp2048.py: sharp 4 at 2048 channels: 3 folds on data 7, then data 50/53 seeds 1-3. Each call runs or resumes the first four unfinished runs
import anneal as a, baselines as b
from edge import G
S=a.S; log=S+'log/sharp2048.jsonl'
s={**G(2048,[32000,16000],32000,.6),'sharp':4.}
jobs=[a.J(s,fold=f) for f in (0,1,2)]+[a.J(s,d,-1,k) for k in (1,2,3) for d in (50,53)]
if __name__=='__main__':
    done={b.key(r) for r in b.read(log)}; todo=[j for j in jobs if b.key(j) not in done]
    print(len(todo),'left',s,flush=True); a.go(todo[:4],log)
