"""
Replica exchange of repeating circuits (one pattern of gates in every cell), with the descent of
pair_descent.c as the local step. python repeat_exchange.py NAME key=value ...

Training examples are drawn as in population_descent.py. With `short`, the training numbers that
fit in fewer bits are also used in the layouts for those lengths (no new numbers). The kept circuit
is the one with the lowest loss + description at the end, on the training data only.
"""
from concurrent.futures import ThreadPoolExecutor

from pair_descent import *
import population_descent as popd
O=dict(seed=1,R=8,K=24,sharp=1.,pair=.5,price=.2,lo=5.,hi=30.,sweeps=10,seconds=60.,many=12,cap=1024,threads=4,mode=1,short=1,exact=0.,grow=1,wait=10,save='',say=1)
def lengths(name,n):
    return [n] if name not in (rd.ROOT,rd.GRID) else list(range(2,n+1))
def data(name,n,examples,rng,short):
    """The training numbers, and the same numbers in shorter layouts where they fit"""
    X,Y=rd.data(name,n,examples,rng);out=[(n,X,Y)]
    if short and name==rd.ROOT:
        W=n+2;a=np.array([sum(int(X[1+2*(2*i*W+j),z])<<(2*(n-1-i)+j) for i in range(n) for j in range(2)) for z in range(X.shape[1])])
        for m in range(2,n):
            keep=a<4**m
            if keep.sum():
                Xm,Ym=rd.data(name,m,int(keep.sum()),np.random.default_rng(0));Wm=m+2;Xm[:]=0;Xm[2+2*(2*np.arange(m)[:,None]*Wm)]=1;Xm[2+2*((2*np.arange(m)[:,None]+1)*Wm)]=1
                for i in range(m):
                    for j in range(2): Xm[1+2*(2*i*Wm+j)]=a[keep]>>(2*(m-1-i)+j)&1
                Ym=np.array([[math.isqrt(int(x))>>j&1 for x in a[keep]] for j in range(m)],np.uint8);out.append((m,Xm,Ym))
    if short and name==rd.GRID:
        sh=lambda u:sum(X[1+2*j].astype(int)<<j for j in range(n)) if u==0 else sum(X[2+2*i*(n+1)].astype(int)<<i for i in range(n))
        a,b=sh(0),sh(1)
        for m in range(2,n):
            keep=(a<2**m)&(b<2**m)
            if keep.sum():
                Xm=np.zeros((1+2*m*(m+1),keep.sum()),np.uint8)
                for i in range(m):
                    for j in range(m+1): Xm[1+2*(i*(m+1)+j)],Xm[2+2*(i*(m+1)+j)]=a[keep]>>j&1,b[keep]>>i&1
                out.append((m,Xm,(a[keep]*b[keep]>>np.arange(2*m)[:,None]&1).astype(np.uint8)))
    return out
class Set(Task):
    """Several layouts side by side, each with its own examples, at most 512 cases (repeated to fill)"""
    def __init__(s,name,parts,K,votes,mode):
        U=rd.INPUTS[name];s.U,s.K,s.votes,s.prefix=U,K,votes,mode;s.C=max(x.shape[1] for _,x,_ in parts);assert s.C<=512
        W=[rd.wiring(name,n,K,votes) for n,_,_ in parts];Mall=sum(len(w[0]) for w in W);ads,vos,XS,YS=[],[],[],[];M0=J0=0
        for (n,X,Y),(ad,vo) in zip(parts,W):
            M=len(ad);d=1+M*U;X,Y=(np.tile(z,(1,-(-s.C//z.shape[1])))[:,:s.C] for z in (X,Y))
            ads.append(np.where(ad==0,0,np.where(ad<d,ad+M0*U,ad-d+1+Mall*U+M0*K)));vos.append(np.where(vo>=0,vo+J0,-1))
            XS.append(X[1:] if XS else X);YS.append(Y);M0+=M;J0+=len(Y)
        s.ad,s.vo=np.concatenate(ads).astype(np.int64),np.concatenate(vos).astype(np.int64)
        s.X,s.Y=np.concatenate(XS),np.concatenate(YS);s.PX,s.PY,s.mask=pack(s.X),pack(s.Y),pack(np.ones((1,s.C),np.uint8))
        s.codes=s.ad.shape[1];s.base=1+(s.codes-1)//(U+K)*U
def run(name,p):
    K,R=p['K'],p['R'];L=table(5,p['sharp']);rng=np.random.default_rng(p['seed']);examples=popd.TUNED[name][0]
    n=4 if name in (rd.ROOT,rd.GRID) else 12
    parts=data(name,n,examples,rng,p['short']);X,Y=parts[0][1],parts[0][2]
    parts=sorted(parts,key=lambda q:q[0]);stage=1 if p['grow'] and len(parts)>1 else len(parts);s=Set(name,parts[:stage],K,5,p['mode'])
    heat=np.geomspace(p['lo'],p['hi'],R);cs=[s.random(rng) for _ in range(R)];lo=np.zeros(R);u=np.zeros(R);fl=s.C*len(s.Y)*L[-1];good=0
    unit=p['price']*(2*np.log(s.codes)+np.log(16));t=time.time();r=0;sweeps=0;nxt=.125;sw=np.zeros(R-1);bestE=np.inf;t0=t
    with ThreadPoolExecutor(p['threads']) as ex:
        while time.time()-t<p['seconds']:
            sd=rng.integers(1<<30,size=R)
            def one(i): lo[i],u[i],_=s.climb(int(sd[i]),L,cs[i],p['price'],p['price'],heat[i],heat[i],p['sweeps'],p['many'],p['pair'],p['cap'],0,0.,p['exact'])
            list(ex.map(one,range(R)));sweeps+=R*p['sweeps'];E=lo+unit*u
            i=int(E.argmin());good+=stage<len(parts) and s.wrong(cs[i])==0
            if stage<len(parts) and (good>=p['wait'] or time.time()-t0>p['seconds']/2/len(parts)):  # the next length joins
                stage+=1;good=0;t0=time.time();s=Set(name,parts[:stage],K,5,p['mode']);fl=s.C*len(s.Y)*L[-1];unit=p['price']*(2*np.log(s.codes)+np.log(16))
                if p['say']: print(f'  {time.time()-t:.0f}s lengths {[q[0] for q in parts[:stage]]}',flush=True)
                continue
            if stage==len(parts) and E[i]<bestE: bestE=E[i];kept=[w.copy() for w in cs[i]];keptu=u[i];keptlo=lo[i]
            for i in range(r%2,R-1,2):
                if np.log(rng.random())<(E[i]-E[i+1])*(1/heat[i]-1/heat[i+1]):
                    cs[i],cs[i+1]=cs[i+1],cs[i];sw[i]+=1
                    for w in (lo,u,E): w[[i,i+1]]=w[[i+1,i]]
            r+=1
            if p['say'] and (time.time()-t)/p['seconds']>nxt:
                nxt+=.125;print(f'  {time.time()-t:.0f}s {sweeps} sweeps | extra loss',(lo-fl).astype(int),'slots',u.astype(int),f'| kept: total {bestE:.0f}',flush=True)
    if p['save']: np.savez(p['save'],A=kept[0],B=kept[1],T=kept[2],X=X,Y=Y)
    return kept,dict(total=bestE,loss=keptlo-fl,slots=keptu,sweeps=sweeps,seconds=time.time()-t)
if __name__=='__main__':
    for x in sys.argv[2:]: k,v=x.split('=');O[k]=type(O[k])(v)
    c,info=run(sys.argv[1],O);print(sys.argv[1],O,info,flush=True)
