"""python bench.py PART PARTS WORLDS(a-b) PAIRS SHARES SECONDS METHODS OUT : one line per run"""
import sys, json, time, itertools, numpy as np, core as C, climb as K, learn as L
def both(X,Y,s,i,k):
    """half the time the exact search; if it cannot prove its answer, random proposals for the rest; all tables vote"""
    t=time.time(); e=L.exact_search(X,Y,s/2)
    if e['proved']: return e
    r=L.learner(X,Y,max(.2,s-(time.time()-t)),i,averaging=False); b=min(e,r,key=lambda q:q['cost']); Os={}
    pool={L.plain(np.maximum(a,0),X,C.readings(X,m))+bytes([m]):(c,a,m) for c,a,m in e['pool']+r['pool'] if c<=b['cost']+3}
    return dict(b,pool=list(pool.values()),proved=0)
def ties(pool,X,Z):
    """tables as cheap as the best: how many, and how often two of them, drawn at random, give different pictures of a fresh grid"""
    low=min(c for c,_,_ in pool); P=[L.answers(L.filled(A,m,X),m,Z) for c,A,m in pool if c<low+1e-6][:600]; n=len(P); d=0.
    for z in range(len(Z)):
        q={}
        for p in P: k=p[z].tobytes(); q[k]=q.get(k,0)+1
        d+=1-sum(v*v for v in q.values())/n/n
    return n,d/len(Z)
METHODS={
 'EP':both,
 'E':lambda X,Y,s,i,k:L.exact_search(X,Y,s),
 'Estrict':lambda X,Y,s,i,k:L.exact_search(X,Y,s,cap=0),
 'Ebits':lambda X,Y,s,i,k:L.exact_search(X,Y,s,states=(1<<k,)),
 'E0':lambda X,Y,s,i,k:L.exact_search(X,Y,s,states=(1,)),
 'P':lambda X,Y,s,i,k:L.learner(X,Y,s,i),
 'Prand':lambda X,Y,s,i,k:L.learner(X,Y,s,i,averaging=False),
 'Pbits':lambda X,Y,s,i,k:L.learner(X,Y,s,i,states=1<<k),
 'P3free':lambda X,Y,s,i,k:L.learner(X,Y,s,i,states=8,price=False)}
def variant(name):
    if ':' not in name: return METHODS[name]
    base,opts=name.split(':'); o={a.split('=')[0]:float(a.split('=')[1]) for a in opts.split(',')}; o={a:int(v) if a in('slack','iters','trials','repairs','most','wide') else v for a,v in o.items()}
    return (lambda X,Y,s,i,k:L.exact_search(X,Y,s,**o)) if base=='E' else lambda X,Y,s,i,k:L.learner(X,Y,s,i,averaging=base=='P',**o)
if __name__=='__main__':
    part,parts=int(sys.argv[1]),int(sys.argv[2]); a,b=[int(v) for v in sys.argv[3].split('-')]; jobs=list(itertools.product(sys.argv[4].split(','),sys.argv[5].split(','),range(a,b+1),sys.argv[7].split('+')))
    try: done={tuple(json.loads(l)['job']) for l in open(sys.argv[8])}
    except FileNotFoundError: done=set()
    A,mask,_=C.world(1); X,Y,_,_=C.data(1,A,mask,1); [variant(m)(X,Y,q,0,1) for m,q in (('E',60),('Estrict',60),('P',.5),('Prand',.5))]  # compile outside the clock
    for p,sh,i,m in jobs[part::parts]:
        if (p,sh,str(i),m) in done: continue
        A,mask,k=C.world(i); X,Y0,Z,V=C.data(i,A,mask,int(p)); Y=L.spoil(Y0,X,float(sh),i); t=time.time()
        if m=='true': r=dict(net=K.nothing(X,Y)-K.total(A,X,Y,mask),A=A,mask=mask)
        else: r=variant(m)(X,Y,float(sys.argv[6]),i,k)
        sec=time.time()-t; ok=lambda P:float((P==V).all(1).mean()); o=dict(job=(p,sh,str(i),m),k=k,net=round(float(r['net']),2),one=ok(L.answers(L.filled(r['A'],r['mask'],X),r['mask'],Z)),bits=int(np.log2(len(r['A']))),rows=int((C.draws(r['A'],X,C.readings(X,r['mask']))[1]>0).sum()),sec=round(sec,2))
        if 'pool' in r: P,s=L.vote(r['pool'],X,Z); o.update(vote=ok(P),sure=float(s.mean()),pool=len(r['pool']))
        if 'proved' in r and r['proved']: n,d=ties(r['pool'],X,Z); o.update(ties=n,tdiff=d)
        for q in('proved','whole','starts','nodes'):
            if q in r: o[q]=int(r[q])
        if m=='true': o['seen']=float(np.mean([not ((C.draws(A,z[None],C.readings(z[None],mask))[1]>0)&(C.draws(A,X,C.readings(X,mask))[1]==0)).any() for z in Z]))
        with open(sys.argv[8],'a') as f: f.write(json.dumps(o)+'\n')
