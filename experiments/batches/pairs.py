import re,glob,collections
R=collections.defaultdict(dict)
for f in sorted(glob.glob('batches/logs/*.txt')):
    for l in open(f):
        if ' || ' not in l or 'discover_sharing.py learn' not in l: continue
        c,r=l.split(' || ',1); m=re.search(r'test\s+([\d.]+)%',r)
        if not m: continue
        a=c.split()[2:]; o={}; i=0
        while i<len(a):
            k=a[i]
            if i+1<len(a) and not a[i+1].startswith('--'): o[k]=a[i+1]; i+=2
            else: o[k]=''; i+=1
        s=o.pop('--seeds','1'); one='--single' in o; o.pop('--single',None)
        for k in ('--sharp','--sharp0','--price','--inputs','--release'):
            if k in o: o[k]=str(float(o[k]))
        R[tuple(sorted(o.items()))][(one,s)]=(float(m[1]),f.split('/')[-1])
for k,v in R.items():
    new={s:x for (q,s),x in v.items() if q}; old={s:x for (q,s),x in v.items() if not q}
    if new and old:
        print(' '.join(a+' '+b for a,b in k if a not in('--free-pattern','--encoding','--examples','--gates')),'\n   old',old,'\n   new',new)
