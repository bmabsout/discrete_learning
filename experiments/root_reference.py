"""The hand-made repeating pattern for the square root (16 gates). A reference for diagnosis only: no search starts from it.

  python root_reference.py   # wrong numbers at 8 and 24 bits, and its description
"""
import numpy as np, reuse_descent as rd, population_descent as pd
K=24;U=2
inp=lambda o,u:1+o*U+u            # o: 0 own cell, 1 previous in pass, 2 last pass column j, 3 j-1, 4 j-2
g=lambda o,k:1+5*U+(o-1)*K+k
own=lambda k:1+5*U+4*K+k
AND,OR,XOR,ANDN,NBA=8,14,6,2,4    # index a+2b. ANDN = a&~b, NBA = ~a&b
def hand():
    R,D,P,x,v,w,bo,t,dec,y,Rn=range(11); m,Qn,c1,c2,c3=19,20,21,22,23
    p={R:(inp(0,0),g(4,Rn),OR),D:(inp(0,1),g(4,Qn),OR),P:(g(2,Qn),0,2),
       x:(g(1,bo),own(D),XOR),v:(g(1,bo),own(R),XOR),w:(own(x),own(v),ANDN),bo:(g(1,bo),own(w),XOR),
       t:(inp(0,1),g(2,bo),AND),dec:(g(1,dec),own(t),OR),y:(g(2,x),own(dec),ANDN),Rn:(g(2,R),own(y),XOR),
       m:(inp(2,1),own(dec),ANDN),Qn:(g(3,P),own(m),OR),c1:(own(m),0,2),c2:(own(m),0,2),c3:(own(m),0,2)}
    a=np.zeros((3,K),int)
    for k,q in p.items(): a[:,k]=q
    return a
def spread(p,M): return [np.repeat(p[i][None],M,0) for i in range(3)]
if __name__=='__main__':
    for n,cnt in ((4,3000),(12,1000)):
        X,Y=rd.data('root(a)',n,cnt,np.random.default_rng(1)); ad,vo=rd.wiring('root(a)',n,K,5)
        c=spread(hand(),len(ad)); print(n,'wrong %',rd.wrong_numbers(rd.predict(c,ad,vo,X,n),Y))
    X,Y=rd.data('root(a)',4,400,np.random.default_rng(1)); ad,vo=rd.wiring('root(a)',4,K,5)
    d,l=pd.nats(spread(hand(),48),ad,vo,X,Y,2,5); print('description',d,'loss',l.sum())
