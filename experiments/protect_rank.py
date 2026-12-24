"""A1: rank of the right repair of a damaged slot among all gates on two signals, under the first-order score
(flip effects of the slot, summed or counted up to the first wrong output). plain: one slot damaged.
tmr: copies 1 and 2 of one signal damaged, rank of the repair of copy 1. Diagnosis only. python protect_rank.py n"""
import sys
import numpy as np
from pair_descent import Task,table,rd
import protect_barrier as diag
n=int(sys.argv[1]);C=200
order=None
def setup(name):
    H,K,fx,dmg=diag.form(name);rng=np.random.default_rng(0);s=Task(rng,'root(a)',(n,),C,K,5);return H,K,s,rng,dmg
def evaluate(s,K,used,c,ov=None,k0=None):
    M=len(s.ad);d=1+2*M;R=1 if ov is None else len(ov);X=np.tile(s.X,(1,R)).astype(np.uint8);V=np.zeros((d+M*K,C*R),np.uint8);V[:d]=X;S=np.zeros((len(s.Y),C*R),int)
    for i in range(M):
        for k in range(K):
            if not used[k]: continue
            v=(c[2][k]>>(V[s.ad[i,c[0][k]]]+2*V[s.ad[i,c[1][k]]]))&1
            if ov is not None and k==k0:
                for z in np.flatnonzero(np.array(ov)==i): v[z*C:(z+1)*C]^=1
            V[d+i*K+k]=v
            if s.vo[i,k]>=0:S[s.vo[i,k]]+=2*v.astype(int)-1
    return V,S
def losses(s,K,S):
    M=len(s.ad);order=[s.vo[i,K-1] for i in range(M) if s.vo[i,K-1]>=0]
    R=S.shape[1]//C;Y=np.tile(s.Y,(1,R)).astype(int);m=(2*Y-1)*S;l=np.log1p(np.exp(-m/5**.5))
    A=l.sum(0);ok=(m>0)[order];lo=l[order];before=np.vstack([np.ones((1,m.shape[1]),bool),np.cumprod(ok,0)[:-1].astype(bool)])
    return A,np.where(before,lo,1.).sum(0)
res={}
for name in ('plain','tmr'):
    H,K,s,rng,dmg=setup(name);M=len(s.ad);d=1+2*M;own=s.codes-K;res[name]={'sum':[],'first':[]}
    sigs=list(range(11))
    for j in sigs:
        for rep in range(2):
            c=[w.copy() for w in H]
            k=dmg[j]; ks=[k] if name=='plain' else [dmg[j],dmg[11+j]]
            for z in ks: c[0][z],c[1][z],c[2][z]=rng.integers(own+z),rng.integers(own+z),rng.integers(1,15)
            used=diag.used(c,K)|diag.used(H,K);lim=own+k
            V,S=evaluate(s,K,used,c);base=losses(s,K,S);_,S2=evaluate(s,K,used,c,list(range(M)),k);f=losses(s,K,S2)
            sig=np.stack([V[s.ad[:,x]].reshape(-1) for x in range(lim)]).astype(np.float32);v=V[d+np.arange(M)*K+k].astype(int)
            for nm,b,g in zip(('sum','first'),base,f):
                q=((b[None]-g.reshape(M,C))*np.where(v==1,-1,1)).reshape(-1).astype(np.float32);e3=(sig*q)@sig.T;s1=sig@q;t=q.sum()
                G=np.stack([t-s1[:,None]-s1[None]+e3,s1[:,None]-e3,s1[None]-e3,e3]);best=np.maximum(G,0).sum(0)
                x,y,tt=H[0][k],H[1][k],H[2][k];true=sum(G[z][x,y]*(tt>>z&1) for z in range(4));iu=np.tril_indices(lim)
                res[name][nm].append(int((best[iu]>true+1e-3).sum()))
        print(name,j,{q:res[name][q][-2:] for q in res[name]},flush=True)
    for q in ('sum','first'):
        r=np.array(res[name][q]);print(name,n,'rows',q,'rank of the right repair: median',np.median(r),'best 12:',(r<12).sum(),'best 100:',(r<100).sum(),'of',len(r),flush=True)
