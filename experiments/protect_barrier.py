"""A1: barrier tests for the plain and the protected (majority of 3 copies, triple_reference.py) form of the reference. Diagnosis only.
  python protect_barrier.py cost | trap | steep plain,tmr PRICE_UNITS DAMAGED REPEATS   (e.g. steep plain,tmr 2 1,2,4 8)"""
import sys,time,multiprocessing as mp
import numpy as np
from pair_descent import LIB,D,I,P,Task,rd,right,table
import triple_reference as tmr, root_reference as hand
L=table(5,1.)
def form(name):
    if name=='plain':
        h=hand.hand();K=24;fx=np.zeros(K,np.int64);return [w.astype(np.int64) for w in h],K,fx,list(range(11))
    a,K,fx,dmg,_=tmr.build();return [w.copy() for w in a],K,fx,dmg
def used(c,K,votes=5,base=11):
    st,u=list(range(K-votes,K)),np.zeros(K,bool);u[st]=True
    while st:
        k=st.pop();q=rd.needs(int(c[2][k]))
        for bit,x in ((1,c[0][k]),(2,c[1][k])):
            if q&bit and x>=base and not u[(x-base)%K]: u[(x-base)%K]=True;st.append((x-base)%K)
    return u
def cost(args):
    name,seed=args;rng=np.random.default_rng(seed);H,K,fx,dmg=form(name);s=Task(rng,'root(a)',(5,),256,K,5,1)
    raw=s.C*len(s.Y)*np.log(2);base=s.probe(L,H,0,0)[0];out=[]
    for k in dmg:
        for _ in range(4):
            c=[w.copy() for w in H];c[0][k],c[1][k],c[2][k]=rng.integers(s.codes-K+k),rng.integers(s.codes-K+k),rng.integers(1,15)
            out.append((s.probe(L,c,0,0)[0]-base)/raw)
    return out
def steep(args):
    name,m,unit,seed=args;rng=np.random.default_rng(seed);H,K,fx,dmg=form(name);s=Task(rng,'root(a)',(5,),64,K,5,1)
    c=[w.copy() for w in H];r=s.random(rng)
    for k in rng.choice(dmg,m,replace=False):
        for w,x in zip(c,r): w[k]=x[k]
    best,g,e,steps=1e30,np.zeros((4,3),np.int64),np.zeros(4),0
    while steps<30:
        q=(best,)
        for k in np.flatnonzero(used(c,K)&(fx==0)):
            LIB.draw(*s.head(L),*map(P,c),I(int(k)),D(unit),D(1.),I(4),P(g),P(e))
            z=e.argmin()
            if e[z]<q[0]-1e-6: q=(e[z],k,*g[z])
        if len(q)==1: break
        best,steps=q[0],steps+1;c[0][q[1]],c[1][q[1]],c[2][q[1]]=q[2:]
    return right(c,'root(a)',12,60,K)==0
if __name__=='__main__':
    what=sys.argv[1]
    with mp.get_context('fork').Pool(4) as pool:
        if what=='cost':
            for name in ('plain','tmr'):
                r=np.concatenate(pool.map(cost,[(name,i) for i in range(4)]))
                print(name,'one random damaged gate: extra loss as share of raw, quartiles',np.percentile(r,[25,50,75]).round(3),'share with no cost',(np.abs(r)<1e-6).mean().round(3),flush=True)
        if what=='steep':
            names=sys.argv[2].split(',');units=[float(u) for u in sys.argv[3].split(',')];ms=[int(m) for m in sys.argv[4].split(',')];reps=int(sys.argv[5])
            for name in names:
                for unit in units:
                    for m in ms:
                        t=time.time();r=pool.map(steep,[(name,m,unit,i) for i in range(reps)],chunksize=1)
                        print(name,'price',unit/12.5,'damaged',m,'recovered',sum(r),'of',reps,f'{time.time()-t:.0f}s',flush=True)
def trap(args):
    """loss when 0, 1, 2 or 3 of the copies (whole chains) are right and the others random: credit for the first right copy?"""
    seed,=args;rng=np.random.default_rng(seed);H,K,fx,dmg=form('tmr');s=Task(rng,'root(a)',(5,),256,K,5,1)
    raw=s.C*len(s.Y)*np.log(2);out=[]
    for good in (0,1,2,3):
        c=[w.copy() for w in H];r=s.random(rng)
        for k in dmg[11*good:]:
            for w,x in zip(c,r): w[k]=x[k]
        out.append(s.probe(L,c,0,0)[0]/raw)
    return out
if __name__=='__main__' and sys.argv[1]=='trap':
    with mp.get_context('fork').Pool(4) as pool:
        r=np.array(pool.map(trap,[(i,) for i in range(16)]))
        print('protected form: loss as share of raw with 0, 1, 2, 3 copies right (the others random), median over 16:',np.median(r,0).round(3),'quartiles',np.percentile(r,[25,75],0).round(3).tolist())
