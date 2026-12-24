import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
import numpy as np, torch, time
from multiprocessing import Pool
from mnist1d.data import get_dataset_args, make_dataset
def go(j):
    seed,bits,w,wd,ep,sd=j; torch.set_num_threads(1); torch.manual_seed(sd)
    a=get_dataset_args(); a.num_samples,a.train_split,a.seed=6000,4000/6000,seed; d=make_dataset(a); x,xt=d['x'],d['x_test']
    q=np.quantile(x,np.arange(1,9)/9); f=(lambda z:np.stack([z>v for v in q],1)) if bits else (lambda z:z[:,None])
    x,xt=(torch.tensor(f(z),dtype=torch.float32) for z in (x,xt)); y,yt=torch.tensor(d['y']),torch.tensor(d['y_test'])
    C=lambda i,s:[torch.nn.Conv1d(i,w,5,s,2),torch.nn.ReLU()]
    m=torch.nn.Sequential(*C(x.shape[1],2),*C(w,2),*C(w,2),torch.nn.Flatten(),torch.nn.Linear(w*5,10)); o=torch.optim.AdamW(m.parameters(),3e-3,weight_decay=wd)
    for e in range(ep):
        for g in o.param_groups: g['lr']=3e-3*(1-e/ep)
        for i in torch.randperm(4000).split(100): o.zero_grad(); torch.nn.functional.cross_entropy(m(x[i]),y[i]).backward(); o.step()
    return 100*(m(xt).argmax(1)!=yt).float().mean().item(), sum(p.numel() for p in m.parameters())
if __name__=='__main__':
    with Pool(4) as p:
        for bits in (0,1):
            g=[(bits,w,wd,30) for w in (25,64) for wd in (.01,1.)]; e=p.map(go,[(7,*c,1) for c in g],chunksize=1); b=g[int(np.argmin([v[0] for v in e]))]
            r=p.map(go,[(42,*b,s) for s in (1,2,3)]); print('CNN on','320 bits' if bits else 'real numbers',b,'tuning data %.1f'%min(v[0] for v in e),'| data 42: %.1f'%np.mean([v[0] for v in r]),[round(v[0],1) for v in r],r[0][1],'weights',flush=True)
