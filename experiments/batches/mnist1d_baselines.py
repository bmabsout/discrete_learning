import sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
import numpy as np, scaling as s
from multiprocessing import Pool
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from mnist1d.data import get_dataset_args, make_dataset
def get(seed,real):
    if real:
        a=get_dataset_args(); a.num_samples,a.train_split,a.seed=6000,4000/6000,seed; d=make_dataset(a); return d['x'],d['y'],d['x_test'],d['y_test']
    X,Y,Xt,Yt=s.mnist1d(4000,8,seed); return X.T.astype(np.float32),Y.argmax(0),Xt.T.astype(np.float32),Yt.argmax(0)
def model(k,o,seed):
    return MLPClassifier((o[0],),alpha=o[1],max_iter=100,random_state=seed,learning_rate_init=1e-3) if k=='net' else RandomForestClassifier(500,random_state=seed,max_features=o) if k=='forest' else HistGradientBoostingClassifier(random_state=seed,max_iter=o)
def go(j):
    data,real,k,o,seed=j; x,y,xt,yt=get(data,real); m=model(k,o,seed).fit(x,y); return 100*np.mean(m.predict(xt)!=yt)
if __name__=='__main__':
    grid=[(r,'net',(w,a)) for r in (0,1) for w in (32,128,512,2048) for a in (1e-4,.1,1.,10.)]+[(r,'forest',f) for r in (0,1) for f in ('sqrt',.3)]+[(1,'boosting',200)]
    with Pool(4) as p:
        e=p.map(go,[(7,*g,1) for g in grid],chunksize=1); best={}
        for g,v in zip(grid,e):
            if v<best.get(g[:2],(99,))[0]: best[g[:2]]=(v,g)
        gs=[b[1] for b in best.values()]; f=np.array(p.map(go,[(42,*g,sd) for g in gs for sd in (1,2,3)],chunksize=1)).reshape(-1,3)
    for g,v,b in zip(gs,f,best.values()): print('real numbers' if g[0] else '320 bits    ',g[1],g[2],'| tuning data %.1f | data 42: %.1f'%(b[0],v.mean()),np.round(v,1).tolist(),flush=True)
