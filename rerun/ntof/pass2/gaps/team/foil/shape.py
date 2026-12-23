"""shape.py -- shape of the n_TOF - bench gap difference and of the n_TOF gap: constant / plane / pinned dome / quadratic, D and C and A; and edge profiles of T in 12.5 mm bins"""
from fl import *; import map2
z=np.load(H/'cmp.npz'); c=np.arange(-175,176,50.); U,Vv=np.meshgrid(c,c)
dome=np.cos(np.pi*U/410)*np.cos(np.pi*Vv/410)
for arm in 'ACD':
    for nm,M in (('n_TOF-bench',z[f'{arm}_n']-z[f'{arm}_b']),('n_TOF gap-30',z[f'{arm}_n']-30.),('bench gap-30',z[f'{arm}_b']-30.)):
        k=np.isfinite(M); y=M[k]; o=np.ones(k.sum()); x,v=U[k]/100,Vv[k]/100; print(arm,nm,'n',k.sum())
        for l,A in (('constant',[o]),('pinned dome',[dome[k]]),('plane',[o,x,v]),('dome+const',[o,dome[k]]),('plane+dome',[o,x,v,dome[k]])):
            A=np.stack(A,1); s,*_=np.linalg.lstsq(A,y,rcond=None); r=y-A@s; print(f'   {l:12s} rms {np.sqrt((r**2).sum()/(len(y)-A.shape[1])):.2f} mm  coef',s.round(2))
print('edge profiles: T (mean X,Y) in 12.5 mm steps from the edge, ns (n)')
E=np.arange(0,101,12.5)
for arm in 'ACD':
    G=fitter(arm); d=map2.ev(arm)
    for lab,u0,u1 in (('x 50..125',50,125),('x -75..0',-75,0)):
        for sg in (-1,1):
            t=200-sg*d['v']; r=[]
            for i in range(8):
                k=(d['u']>u0)&(d['u']<u1)&(t>=E[i])&(t<E[i+1])
                r.append('   .   ' if k.sum()<40 else '%4.0f(%d)'%(np.mean([G.fit(np.median(d[p][k],0))[1] for p in 'XY']),k.sum()))
            print(arm,lab,'top' if sg>0 else 'bottom',' '.join(r))
