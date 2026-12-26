"""exact_search against complete enumeration (0 bits, all tables with up to 2 readings) and against the first search"""
import core as C, climb as K, learn as L, numpy as np, itertools, time
def every(X,Y,mask):
    O=C.readings(X,mask); rs=[r for r in range(16) if r&~mask==0]; N=C.ncells(X); b=1e18
    for t in itertools.product(itertools.product(range(2),range(5)),repeat=len(rs)):
        A=np.zeros((1,16,3),int)
        for r,(w,m) in zip(rs,t): A[0,r]=w,m,0
        b=min(b,C.cost(A,X,O,Y,N,C.rowprice(1))[0])
    return b+C.fixed(1)
def every2(X,Y):  # 1 bit, no readings: two rows of 20
    O=C.readings(X,0); N=C.ncells(X); b=1e18
    for t in itertools.product(itertools.product(range(2),range(5),range(2)),repeat=2):
        A=np.zeros((2,16,3),int); A[0,:]=t[0]; A[1,:]=t[1]; b=min(b,C.cost(A,X,O,Y,N,C.rowprice(2))[0])
    return b+C.fixed(2)
for i,sh in ((3,0),(5,.03),(1,.03),(12,.01),(15,.03),(10,0),(4,.03),(5,.01),(6,.03),(9,.03)):
    A,mask,k=C.world(i); X,Y,_,_=C.data(i,A,mask,3); Y=L.spoil(Y,X,sh,i); e=min(every(X,Y,m) for m in (0,1,2,4,8,3,10)); 
    full=L.exact_search
    r=1e18
    for m in (0,1,2,4,8,3,10):
        N=C.ncells(X); B=np.array([1e9,1e9,0.]); st=np.array([0,10**9,0]); keep=np.zeros((4,1,16,3),int); L.below(1,X,C.readings(X,m),Y,N,C.rowprice(1),B,keep,st,10**6); r=min(r,B[1]+C.fixed(1))
    B=np.array([1e9,1e9,0.]); st=np.array([0,10**9,0]); keep=np.zeros((4,2,16,3),int); L.below(2,X,C.readings(X,0),Y,N,C.rowprice(2),B,keep,st,10**6)
    print(i,sh,'enumeration %.4f search %.4f | 1 bit, no readings: %.4f %.4f'%(e,r,every2(X,Y),B[1]+C.fixed(2)),flush=True); assert abs(e-r)<1e-6 and abs(every2(X,Y)-B[1]-C.fixed(2))<1e-6
    for q in range(st[2]): assert abs(C.cost(np.where(keep[min(q,3)]<0,0,keep[min(q,3)]),X,C.readings(X,0),Y,N,C.rowprice(2))[0]-B[1])<1e-6 or (keep[min(q,3)][:,:,1]<0).any()
