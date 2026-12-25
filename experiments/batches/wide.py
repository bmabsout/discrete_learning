# wide.py: runs gate network jobs in several sittings. fit is baselines.Gates.fit (sharp=1, no noise, no flips) plus a saved state
# usage: wide.py test | mem | fold0 | folds HEAD | final1 HEAD | final2 HEAD [minutes]
import sys, os, json, time, hashlib, resource
S='/tmp/claude-0/s/181724573255/scratchpad/'
sys.path[:0]=[S,S+'ours/batches']
import numpy as np, baselines as b
from edge import G
from multiprocessing import get_context
class Stop(Exception): pass
now={}
def fit(self,X,y,seed,steps,tau,lr=.01,wd=0.,batch=128,decay=1,noise=0.,flip=0.,sharp=1.,watch=None):
    assert decay==1 and not noise and not flip and sharp==1
    rng,w,self.sharp=np.random.default_rng(seed+1000),self.w,sharp
    t,p,dt,m,s=np.empty((len(w),4),np.float32),np.empty_like(w),np.empty((len(w),4),np.float32),np.zeros_like(w),np.zeros_like(w)
    V,Gr=np.empty((2,self.d+len(self.A),batch),np.float32)
    n,scale,order=len(self.group),1/(tau*(self.group==0).sum()**.5),np.empty(0,int)
    first,path,begin,before=0,now['path'],time.time(),0.
    track=watch.__closure__[watch.__code__.co_freevars.index('track')].cell_contents if watch else []
    if os.path.exists(path):
        z=np.load(path,allow_pickle=True); w[:],m[:],s[:],order=z['w'],z['m'],z['s'],z['order']
        first,before=int(z['step']),float(z['seconds']); rng.bit_generator.state=json.loads(str(z['rng'])); track[:]=z['track'].tolist()
    now['before']=before
    def save(step):
        np.savez(path+'.new.npz',w=w,m=m,s=s,order=order,step=step,seconds=before+time.time()-begin,rng=json.dumps(rng.bit_generator.state),track=np.array(track))
        os.replace(path+'.new.npz',path)
    for step in range(first,steps):
        if len(order)<batch: order=np.concatenate([order,rng.permutation(len(X))])
        pick,order=order[:batch],order[batch:]
        V[:self.d]=X[pick].T
        b.mix(w,t,p)
        b.forward(self.d,self.A,self.B,self.K,t,V)
        Z=self.member@V[-n:]*scale
        q=np.exp(Z-Z.max(0)); q/=q.sum(0)
        q[y[pick],np.arange(batch)]-=1
        Gr[:-n],dt[:]=0,0
        Gr[-n:]=self.member.T@(q*scale/batch).astype(np.float32)
        b.backward(self.d,self.A,self.B,self.K,t,V,Gr,dt)
        f=step/steps
        b.adam(w,p,t,dt,m,s,step+1,np.float32(lr*(.5+.5*np.cos(np.pi*f))),np.float32(wd))
        if watch and (step+1)%(steps//5)==0: watch(step+1)
        if (step+1)%500==0 or (now['cut'] and step+1==now['cut']):
            save(step+1)
        if step+1<steps and (time.time()>now['end'] or step+1==now['cut']):
            save(step+1); raise Stop(f'{step+1} of {steps}, {before+time.time()-begin:.0f} s')
b.Gates.fit=fit
def one(a):
    job,end,cut=a
    now.update(path=S+'ck/'+hashlib.md5(b.key(job).encode()).hexdigest()+'.npz',end=end,cut=cut,before=0.)
    try:
        r=b.run(job); r['seconds']=round(r['seconds']+now['before'],1); return r
    except Stop as e: return {'paused':str(e),**job}
def go(jobs,log,minutes=112,cut=0,workers=4):
    end=time.time()+60*minutes; done={b.key(r) for r in b.read(log)}; todo=[j for j in jobs if b.key(j) not in done]
    with get_context('spawn').Pool(workers,maxtasksperchild=1) as pool, open(log,'a') as f:
        for r in pool.imap_unordered(one,[(j,end,cut) for j in todo],chunksize=1):
            if 'paused' in r: print('paused',r['paused'],r['kind'],r['data'],r['fold'],r['seed'],r['setting']['head'],flush=True)
            else: f.write(json.dumps(r)+'\n'); f.flush(); print('done',r['error'],r['relaxed'],r['seconds'],r['data'],r['fold'],r['seed'],r['setting']['head'],flush=True)
def J(s,data=7,fold=0,seed=1): return dict(model='gates',inputs='good',kind='half-mirrored',examples=4000,data=data,seed=seed,fold=fold,setting=s)
W=lambda h:G(2048,[h,h//2],32000,.6)
if __name__=='__main__':
    c=sys.argv[1]; h=int(sys.argv[2]) if len(sys.argv)>2 else 0
    if c=='test':
        j=J(G(20,[400,200],1000,.6)); log=S+'ck/test.jsonl'
        go([j],log,cut=333); go([j],log,cut=700); go([j],log); a=b.read(log)[-1]
        import importlib; del sys.modules['baselines']; import baselines as clean
        o=clean.run(j); print({k:(a[k],o[k]) for k in o if a[k]!=o[k]})
    elif c=='mem':
        now.update(path=S+'ck/mem.npz',end=1e18,cut=60,before=0.)
        t=time.time()
        try: b.run(J(W(32000)))
        except Stop as e: print(e)
        g=b.Gates(lambda r:b.tree_net(r,2048,head=[32000,16000],bits=112),1,'pass',5.,4480); print('gates',len(g.A),'distinct',len(g.w))
        t=time.time(); g.counts(np.zeros((800,4480),np.float32),True); print('evaluation %.0f s'%(time.time()-t),'peak MB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    elif c=='fold0': go([J(W(32000)),J(W(16000))],S+'log/good.jsonl')
    elif c=='folds': go([J(W(h),fold=f) for f in (1,2)],S+'log/good.jsonl')
    elif c=='final': go([J(W(h),d,-1,s) for s in (1,2,3) for d in (50,53)],S+'log/final_good.jsonl')
