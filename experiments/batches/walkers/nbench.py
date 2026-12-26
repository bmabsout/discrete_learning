import sys, json, itertools, time, numpy as np, core as C, learn as L, nca
"""python nbench.py PART PARTS WORLDS PAIRS SHARES SECONDS CONFIGS(name:k=v,..+..) OUT"""
part,parts=int(sys.argv[1]),int(sys.argv[2]); a,b=[int(v) for v in sys.argv[3].split('-')]; jobs=list(itertools.product(sys.argv[4].split(','),sys.argv[5].split(','),range(a,b+1),sys.argv[7].split('+')))
try: done={tuple(json.loads(l)['job']) for l in open(sys.argv[8])}
except FileNotFoundError: done=set()
for p,sh,i,m in jobs[part::parts]:
    if (p,sh,str(i),m) in done: continue
    A,mask,k=C.world(i); X,Y,Z,V=C.data(i,A,mask,int(p)); Y=L.spoil(Y,X,float(sh),i); t=time.time(); o={q.split('=')[0]:float(q.split('=')[1]) for q in m.split(':')[1].split(',')} if ':' in m else {}
    P,r=nca.train(X,Y,Z,float(sys.argv[6]),i,**o)
    with open(sys.argv[8],'a') as f: f.write(json.dumps(dict(job=(p,sh,str(i),m),k=k,one=float((P==V).all(1).mean()),cells=float((P==V)[Z==0].mean()),bits=-1,net=0,sec=round(time.time()-t,2),**r))+'\n')
