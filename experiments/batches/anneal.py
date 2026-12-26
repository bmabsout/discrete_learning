# anneal.py: wide.py with the annealing options of baselines.Gates.fit (sharp, noise), 1024 channels
# usage: anneal.py test | a | b | folds I J | final I   (I, J: places in the list C)
import sys, os, json, time
S='/tmp/claude-0/s/181724573255/scratchpad/'
sys.path[:0]=[S,S+'ours/batches']
import numpy as np, baselines as b
from edge import G
from wide import Stop, now, go, J
def fit(self,X,y,seed,steps,tau,lr=.01,wd=0.,batch=128,decay=1,noise=0.,flip=0.,sharp=1.,watch=None):
    assert decay==1 and not flip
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
        u=w-np.float32(noise)*np.log(rng.standard_exponential(w.shape,np.float32)+np.float32(1e-12)) if noise else w
        b.mix(u*np.float32(sharp**min(1.,step/steps/.8)) if sharp!=1 else u,t,p)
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
N=lambda wd=.05,z=5.,**k:{**G(1024,[16000,8000],32000,.6),'wd':wd,'z':z,**k}
C=[N(sharp=2.),N(sharp=4.),N(sharp=10.),N(noise=.3),N(noise=1.),N(sharp=4.,noise=.3),N(sharp=4.,wd=.1),N(sharp=4.,z=2.5)]
if __name__=='__main__':
    c,i=sys.argv[1],[int(x) for x in sys.argv[2:]]
    if c=='test':
        log=S+'ck/test2.jsonl'
        for k in (dict(sharp=4.),dict(noise=.3),dict(sharp=4.,noise=.3)):
            j=J({**G(20,[400,200],1000,.6),**k}); go([j],log,cut=333); go([j],log,cut=700); go([j],log)
    elif c in 'ab': go([J(s) for s in (C[:4] if c=='a' else C[4:])],S+'log/good.jsonl')
    elif c=='folds': go([J(C[k],fold=f) for k in i for f in (1,2)],S+'log/good.jsonl')
    elif c=='final': go([J(C[i[0]],d,-1,s) for s in (1,2,3) for d in (50,53)],S+'log/final_good.jsonl')
