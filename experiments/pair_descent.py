"""Python side of pair_descent.c: examples packed 512 to a register, a call per chain, and the tests (python pair_descent.py)"""
import ctypes,math,os,subprocess,sys,time
import numpy as np
import reuse_descent as rd
here=os.path.dirname(os.path.abspath(__file__))
def library():
    src,lib=os.path.join(here,'pair_descent.c'),os.path.join(here,'libpair_descent.so')
    if not os.path.exists(lib) or os.path.getmtime(lib)<os.path.getmtime(src):
        subprocess.run(['gcc','-O3','-march=native','-ffast-math','-shared','-fPIC','-o',lib,src,'-lm'],check=True)
    l=ctypes.CDLL(lib);l.draw.restype=None;l.climb.restype=l.probe.restype=ctypes.c_double;return l
LIB=library()
I=ctypes.c_int64;D=ctypes.c_double;P=lambda a:a.ctypes.data_as(ctypes.c_void_p)
def pack(X):
    Q=np.zeros((len(X),512),np.uint8);Q[:,:X.shape[1]]=X
    return np.packbits(Q,axis=1,bitorder='little').view(np.uint64).copy()
def table(votes,sharp): return np.array([math.log1p(math.exp(-m*sharp/votes**.5)) for m in range(-votes,votes+1)])
class Task:
    """Examples of one or several lengths, their layouts side by side. At most 512 cases"""
    def __init__(s,rng,name,ns,C,K,votes,prefix=1):
        s.prefix=prefix
        U=rd.INPUTS[name];s.U,s.K,s.votes,s.C=U,K,votes,C
        W=[rd.wiring(name,n,K,votes) for n in ns];Mall=sum(len(w[0]) for w in W);ads,vos,XS,YS=[],[],[],[];M0=J0=0
        for n,(ad,vo) in zip(ns,W):
            X,Y=rd.data(name,n,C,rng);X=X[:,:C];Y=Y[:,:C];M=len(ad);d=1+M*U
            if X.shape[1]<C: X,Y=(np.tile(z,(1,-(-C//z.shape[1])))[:,:C] for z in (X,Y))
            ads.append(np.where(ad==0,0,np.where(ad<d,ad+M0*U,ad-d+1+Mall*U+M0*K)));vos.append(np.where(vo>=0,vo+J0,-1))
            XS.append(X[1:] if XS else X);YS.append(Y);M0+=M;J0+=len(Y)
        s.ad,s.vo=np.concatenate(ads).astype(np.int64),np.concatenate(vos).astype(np.int64)
        s.X,s.Y=np.concatenate(XS),np.concatenate(YS);s.PX,s.PY,s.mask=pack(s.X),pack(s.Y),pack(np.ones((1,C),np.uint8))
        s.codes=s.ad.shape[1];s.base=1+(s.codes-1)//(U+K)*U
    def head(s,L): return [I(v) for v in (len(s.ad),s.K,s.codes,s.base,s.votes,len(s.Y),1+len(s.ad)*s.U)]+[P(v) for v in (s.ad,s.vo,s.PX,s.PY,s.mask,L)]+[I(s.prefix)]
    def climb(s,seed,L,c,price0,price1,h0,h1,sweeps,many=12,pair=.5,cap=2048,tries=0,scan=0.,exact=0.,fixed=None):
        """Changes c in place, returns loss, slots in use, accepted changes of three kinds"""
        fixed=np.zeros(s.K,np.int64) if fixed is None else fixed;st=np.zeros(2);n=np.zeros(6,np.int64)
        LIB.climb(I(seed),*s.head(L),D(price0),D(price1),D(h0),D(h1),I(sweeps),I(many),D(pair),I(cap),I(tries),D(scan),D(exact),P(fixed),*map(P,c),P(st),P(n))
        return st[0],int(st[1]),n
    def probe(s,L,c,i,k):
        q=np.zeros(512,np.float32);return LIB.probe(*s.head(L),*map(P,c),I(i),I(k),P(q)),q
    def wrong(s,c): return rd.wrong_numbers(rd.predict([np.repeat(w[None],len(s.ad),0) for w in c],s.ad,s.vo,s.X,len(s.Y)),s.Y)
    def random(s,rng): return [rng.integers(0,s.codes-s.K+np.arange(s.K)).astype(np.int64) for _ in range(2)]+[rng.integers(1,15,s.K).astype(np.int64)]
def right(c,name,n,cnt,K,votes=5,seed=99):
    X,Y=rd.data(name,n,cnt,np.random.default_rng(seed));ad,vo=rd.wiring(name,n,K,votes)
    return rd.wrong_numbers(rd.predict([np.repeat(w[None],len(ad),0) for w in c],ad,vo,X,len(Y)),Y)
def check():
    rng=np.random.default_rng(0);L=table(5,1.)
    for mode in (0,1,2,3):
      prefix,force=mode&1,mode>>1
      for name,ns in (('root(a)',(3,)),('root(a)',(2,3)),('a + b + c',(4,)),('a * b',(3,))):
          s=Task(rng,name,ns,100,24,5,mode);M,K=len(s.ad),24;done=0
          def full(c,ov=None):
              V=list(s.X.astype(int));S=np.zeros((len(s.Y),100),int)
              for i in range(M):
                  for k in range(K):
                      v=c[2][k]>>(V[s.ad[i,c[0][k]]]+2*V[s.ad[i,c[1][k]]])&1
                      if ov and ov[:2]==(i,k): v=np.full(100,ov[2])
                      V.append(v)
                      if s.vo[i,k]>=0:S[s.vo[i,k]]+=2*v-1
                  if force and s.vo[i,K-1]>=0: V[-5:]=[s.Y[s.vo[i,K-1]].astype(int)]*5
              m=(2*s.Y.astype(int)-1)*S;l=np.log1p(np.exp(-m/5**.5))
              if prefix:
                  good=np.ones(100,bool)
                  for j in [s.vo[i,K-1] for i in range(M) if s.vo[i,K-1]>=0]: l[j]=np.where(good,l[j],np.log(2));good&=m[j]>0
              return l.sum(0)
          for rep in range(10):
              c=s.random(rng);l=full(c).sum()
              for _ in range(20):
                  i,k=int(rng.integers(M)),int(rng.integers(K));e,q=s.probe(L,c,i,k);assert abs(e-l)<1e-3
                  r=full(c,(i,k,0))-full(c,(i,k,1));assert np.abs(q[:100]-r).max()<1e-3 and (q[100:]==0).all();done+=(r!=0).any()
              lo,n,_=s.climb(rep,L,c,1.,1.,5.,2.,5,tries=500*(rep%2),scan=.5*(rep%3),exact=.3*(rep%4));assert abs(lo-full(c).sum())<1e-3,(lo,full(c).sum())
          print('prefix',prefix,'force',force,name,ns,done,'flip effects and the loss after 5 sweeps agree with plain evaluation')
if __name__=='__main__': check()
