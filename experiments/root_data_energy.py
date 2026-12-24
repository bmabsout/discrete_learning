"""loss + description on the common set of root_data.py (seed given), for saved circuits (python root_data_energy.py SEED FILE.npz ...); protected ones with protect=8 K=48"""
import sys
import numpy as np
import root_data as rdat, repeat_exchange as rx
from pair_descent import table
from protected_descent import PSet
seed=int(sys.argv[1]);L=table(5,1.)
common=rdat.draw('root(a)',6,512,np.random.default_rng(seed+10**6))
for f in sys.argv[2:]:
    z=np.load(f);c=[z[k].astype(np.int64) for k in 'ABT'];K=len(c[0]);prot=(c[2]==16).any()
    s=PSet('root(a)',common,K,5,1,8) if prot else rx.Set('root(a)',common,K,5,1)
    lo=s.probe(L,c,0,0)[0];fl=s.C*len(s.Y)*L[-1]
    # slots in use: from the votes back (a protected slot needs the three before it)
    u=set();st=list(range(K-5,K))
    from pair_descent import rd
    while st:
        k=st.pop()
        if k in u: continue
        u.add(k)
        if c[2][k]==16: st+=[k-1,k-2,k-3];continue
        q=rd.needs(int(c[2][k]))
        for bit,x in ((1,c[0][k]),(2,c[1][k])):
            if q&bit and x>=11: st.append(int((x-11)%K))
    unit=.2*(2*np.log(s.codes)+np.log(16))
    print(f,'extra loss %.0f'%(lo-fl),'slots',len(u),'total %.0f'%(lo+unit*len(u)),'wrong numbers',s.wrong(c),'of',s.C)
