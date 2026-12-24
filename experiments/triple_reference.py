"""Protected form of the hand-made square-root pattern (diagnosis only): every signal another cell reads is
computed by 3 copies (each with its own copy of the chain) and the reader sees their majority."""
import numpy as np, root_reference as rr
U=2
def build():
    H=rr.hand();K0=24
    sig=list(range(11))+[19,20]            # R,D,P,x,v,w,bo,t,dec,y,Rn,m,Qn
    # cross-cell reads (offset, slot) in the reference
    R=[]
    for k in range(K0):
        for q in (0,1):
            x=int(H[q][k])
            if 1+5*U<=x<1+5*U+4*K0:
                o,s=(x-1-5*U)//K0+1,(x-1-5*U)%K0
                if (o,s) not in R: R.append((o,s))
    nm=4*len(R);K=nm+3*len(sig)+5
    g=lambda o,k:1+5*U+(o-1)*K+k;own=lambda k:1+5*U+4*K+k
    chain=lambda c,s:nm+len(sig)*c+sig.index(s)
    a=np.zeros((3,K),np.int64)
    for r,(o,s) in enumerate(R):          # majority of the three copies of s in cell offset o
        x,y,z=(g(o,chain(c,s)) for c in range(3));b=4*r
        a[:,b]=(x,y,8);a[:,b+1]=(x,y,14);a[:,b+2]=(z,own(b+1),8);a[:,b+3]=(own(b),own(b+2),14)
    def mp(x,c):
        x=int(x)
        if 1+5*U<=x<1+5*U+4*K0: o,s=(x-1-5*U)//K0+1,(x-1-5*U)%K0;return own(4*R.index((o,s))+3)
        if x>=1+5*U+4*K0: return own(chain(c,x-1-5*U-4*K0))
        return x
    for c in range(3):
        for s in sig: a[:,chain(c,s)]=(mp(H[0][s],c),mp(H[1][s],c),H[2][s])
    for v,c in enumerate((0,1,2,0,1)): a[:,K-5+v]=(own(chain(c,19)),0,2)
    fixed=np.zeros(K,np.int64);fixed[:nm]=1;fixed[K-5:]=1
    damage=[chain(c,s) for c in range(3) for s in range(11)]
    return a,K,fixed,damage,R
if __name__=='__main__':
    a,K,fixed,damage,R=build();print('reads',R,'K',K)
    np.savez("triple_ref.npz",A=a[0],B=a[1],T=a[2])
