"""signals a learner can compute without the truth, against whether g is right. python warn.py T E kinds seed | outside KIND E seed"""
import sys,json
from shared_slots import *
rd=lambda x:round(float(x),3)
def signals(X,Y,seed):
    T=len(X); ts=Tasks(X,Y); x,S,g,K=ts.learn(seed=seed); g=np.asarray(g); L=ts.loss(S,g,K); Lr=np.array([raw(X[t],Y[t],X[t][:,:1])[0] for t in range(T)]); r=dict(gain=rd(Lr.sum()-x),K=K,wires=len(S),helped=int((L<Lr).sum()))
    used=sorted(set(g.tolist())); gap=[]
    for v in range(len(g)):  # what moving one row to another symbol would cost
        c=[]
        for k in used:
            if k!=g[v]: h=g.copy(); h[v]=k; c.append(ts.loss(S,h,K).sum()-L.sum())
        gap.append(min(c) if c else 0.)
    r['gap_min']=rd(min(gap)); r['unsettled']=int((np.array(gap)<3).sum()); r['rows']=len(g)
    P=[]  # which tasks tell which two symbols apart
    for i,a in enumerate(used):
        for b in used[i+1:]: h=np.where(g==b,a,g); P.append(ts.loss(S,h,K)-L>3)
    P=np.array(P).reshape(-1,T); r['pairs_seen_by']=P.sum(1).tolist(); r['reader_kinds']=len({tuple(c) for c in P.T if c.any()}); r['symbols']=len(used)
    if T>1:  # learned on one half of the tasks, tried on the other half
        s=np.zeros(T)
        for f in (0,1):
            i=np.arange(T)%2==f; _,S2,g2,K2=Tasks(X[i],Y[i]).learn(seed=seed); s[~i]=Lr[~i]-Tasks(X[~i],Y[~i]).loss(S2,g2,K2)
        r['held_out']=rd(s.sum()); r['held_out_tasks']=int((s>0).sum()); r['held_out_worst']=rd(s.min())
    return r,(S,g,K)
def describe(S,g,w):
    """what the found function computes, over all 4096 inputs: bits of information"""
    A=(np.arange(4096)[None]>>np.arange(12)[:,None])&1; f=np.asarray(g)[column(A,S)]; t=w.g[column(A,w.S)]
    def H(*c): _,n=np.unique(np.stack(c),axis=1,return_counts=True); p=n/4096; return -(p*np.log2(p)).sum()
    out=[i for i in range(12) if i not in w.S]; d=dict(H_true=rd(H(t)),H_found=rd(H(f)),shared=rd(H(f)+H(t)-H(f,t)),true_wires_kept='%d/%d'%(len(set(S)&set(w.S)),len(w.S)),other_wires=len(set(S)-set(w.S)))
    d['left_given_true']=rd(H(f,t)-H(t)); b=[(H(f,t,A[i])-H(t,A[i]),i) for i in range(12)]; m=min(b); d['left_given_true_and_best_bit']=rd(m[0]); d['that_bit_is_g_wire']=m[1] in w.S
    d['bits_alone']=sorted([rd(H(f)+H(A[i])-H(f,A[i])) for i in range(12)],reverse=True)[:3]; return d
if sys.argv[1]=='outside':
    kind,E,seed=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); T=20; ws,new,rng=world(kind,T,E,seed); fs=[new(i) for i in range(T)]; X=rng.integers(0,2,(T,12,E)); Y=np.array([f(x) for (_,f),x in zip(fs,X)])^(rng.random((T,E))<.1); w=ws[0]; r,h=signals(X,Y,seed); R=dict(cell=kind,E=E,T=T,seed=seed,**r)
else:
    T,E,kinds,seed=map(int,sys.argv[1:]); w=World(seed,5,2,kinds=kinds); fs=[w.task() for _ in range(T)]; d=[w.data(f,E) for f in fs]; r,h=signals(np.array([a for a,_ in d]),np.array([b for _,b in d]),seed); R=dict(cell='kinds%d'%kinds,E=E,T=T,seed=seed,**r)
R['right'],e=compare(h[0],h[1],w.S,w.g); R['entries']=rd(e); R['what']=describe(h[0],h[1],w); print(json.dumps(R),flush=True)
