from hi import *; import glob
d=f((8.5,13),(20,79),bars=(4,),lab='C1'); T,n,m=d[5],d[6],d[7]; r=(n-m)/np.sqrt(m); print('C1 worst ms',[(int(T[i]),round(r[i],1),int(n[i])) for i in np.argsort(-abs(r))[:6]])
i=np.argmax(abs(r)); t0=T[i]; S='/media/dylan/data/x17/holistic2/lifetime/ev/'; b=[]; tot={}
for f_ in sorted(glob.glob(S+'2*.npz')):
    z=np.load(f_)
    if 'T' not in z.files: continue
    x=z['T']; k=(x['ctl']==0)&(x['t']>20)&(x['t']<79); x=x[k]; u,c=np.unique(x['b'],return_counts=True); big=u[c>200]; ex=c.mean()
    for q in big: v=x[x['b']==q]; b.append((f_[-10:-4],int(q),len(v),round(float(v['t'].min()),1),round(float(v['t'].max()),1),np.bincount(v['a']*2+v['bar'],minlength=8).tolist()))
    y=x[(x['a']==2)&(x['bar']==0)&(x['E']>8.5)&(x['E']<13)]; w,c2_=np.unique(y['b'],return_counts=True)
    for q,cc in zip(w,c2_):
        if cc>=8: tot[(f_[-10:-4],int(q))]=(int(cc),np.round(np.sort(y['t'][y['b']==q]),2)[:6].tolist())
print('windows with >200 triggers in 20-79 ms',len(b)); print(*b[:15],sep='\n'); print('C1 high-energy windows >=8',len(tot)); print(*list(tot.items())[:12],sep='\n')
