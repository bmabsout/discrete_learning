"""The hand-made pattern written in the layout of protected_descent.py (K=48, 8 protected slots), with identical
copies. Diagnosis only: shows that the search space of the protected form contains a general circuit."""
import numpy as np
K=48;U=2;MAJ=16
inp=lambda o,u:1+o*U+u
g=lambda o,k:1+5*U+(o-1)*K+k
own=lambda k:1+5*U+4*K+k
AND,OR,XOR,ANDN=8,14,6,2
def build():
    a=np.zeros((3,K),np.int64)
    R,P,x,bo,dec,Rn,Qn=4,9,14,19,24,29,34   # protected slots (majorities)
    D,t,v,w,y,m=0,5,10,15,25,30              # free slots
    def put(k,q): a[:,k]=q
    def copies(b,q):
        for z in range(3): put(5*b+1+z,q)
    put(D,(inp(0,1),g(4,Qn),OR));copies(0,(inp(0,0),g(4,Rn),OR))
    put(t,(inp(0,1),g(2,bo),AND));copies(1,(g(2,Qn),0,2))
    put(v,(g(1,bo),own(R),XOR));copies(2,(g(1,bo),own(D),XOR))
    put(w,(own(x),own(v),ANDN));copies(3,(g(1,bo),own(w),XOR))
    copies(4,(g(1,dec),own(t),OR))
    put(y,(g(2,x),own(dec),ANDN));copies(5,(g(2,R),own(y),XOR))
    put(m,(inp(2,1),own(dec),ANDN));copies(6,(g(3,P),own(m),OR))
    for k in range(43,48): put(k,(own(m),0,2))
    for b in range(8): a[:,5*b+4]=(0,0,MAJ)
    return a
if __name__=='__main__':
    a=build();np.savez('protected_ref.npz',A=a[0],B=a[1],T=a[2])
