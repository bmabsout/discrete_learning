import contextlib, io
S='/tmp/claude-0/s/607723814317/scratchpad'
with contextlib.redirect_stdout(io.StringIO()): exec(open(S+'/paired_nets.py').read())
K=('ordinary','half_mirrored'); rng=np.random.default_rng(1)
m=lambda net,d,k,n: wrong[net,d,k,n].mean(0)
for d in (7,98):
    t=[np.load(f'{S}/circuits_fast_pool/{k}_data{d}_pool32000_tests10000_examples8000_gates16384_seed1.npz')['test'] for k in K]
    print('data',d,'same test classes in both kinds',(t[0]==t[1]).all())
for net in ('cnn','window'):
    for ks in (K,K[:1],K[1:]):
        x={d:np.mean([(m('circuit',d,k,32000)-m(net,d,k,32000))-(m('circuit',d,k,8000)-m(net,d,k,8000)) for k in ks],0) for d in (7,98)}
        lr=lambda I: np.mean([np.log(m('circuit',d,k,32000)[I[d]].mean()/m(net,d,k,32000)[I[d]].mean()*m(net,d,k,8000)[I[d]].mean()/m('circuit',d,k,8000)[I[d]].mean()) for d in (7,98) for k in ks])
        b=[lr({d:rng.integers(0,10000,10000) for d in (7,98)}) for _ in range(1000)]
        print(net,ks,f'gap change {50*sum(v.mean() for v in x.values()):+.4f} +- {(se(x[7])**2+se(x[98])**2)**.5/2:.4f} (clustered); log ratio {lr({7:slice(None),98:slice(None)}):+.3f} +- {np.std(b):.3f}')
    v=np.array([[(100*((m("circuit",d,k,32000)-m(net,d,k,32000))-(m("circuit",d,k,8000)-m(net,d,k,8000))).mean()), se((m("circuit",d,k,32000)-m(net,d,k,32000))-(m("circuit",d,k,8000)-m(net,d,k,8000)))] for k in K for d in (7,98)])
    print(net,'as registered',v[:,0].mean(),(v[:,1]**2).sum()**.5/4)
    for s in range(3):
        g=[100*((m('circuit',d,k,32000)-wrong[net,d,k,32000][s])-(m('circuit',d,k,8000)-wrong[net,d,k,8000][s])).mean() for k in K for d in (7,98)]
        print('   seed',s+1,'gap changes',np.round(g,2),'mean',round(np.mean(g),3))
print('means over data 7 and 98; falls in points, and factors')
for net in ('circuit','cnn','window'):
    for k in K:
        e=[50*sum(m(net,d,k,n).mean() for d in (7,98)) for n in N]
        f=[(sum(se(m(net,d,k,a)-m(net,d,k,b))**2 for d in (7,98)))**.5/2 for a,b in zip(N,N[1:])]
        print(net,k,*(f'{v:.4f}' for v in e),'| falls',*(f'{a-b:+.3f}+-{s:.3f}' for a,b,s in zip(e,e[1:],f)),'| kept',*(f'{b/a:.3f}' for a,b in zip(e,e[1:])),f'| per doubling overall {(e[2]/e[0])**.5:.3f}')
