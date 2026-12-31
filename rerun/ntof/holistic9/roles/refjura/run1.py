from fit import *
m=pd.read_parquet('lines.parquet'); E,W=cnt(m); print(int(E.sum()),int(W.sum()),'cells',((E+W)>0).sum()); A=acc(); np.save('acc.npy',A)
c=lambda s:np.histogram2d(SX.ravel(),ELV.ravel(),[SXB,EB],weights=A[s].ravel())[0]; r=c(1)/c(0); print('odd part of the measured efficiency maps, W/E per cell: min %.2f max %.2f'%(r.min(),r.max())); print(np.round(r[:,[0,1,2,3,5,8]],2).tolist())
U=acc(f=lambda p,x,y:((np.abs(x-{'A':-16.35,'C':17.3}[p])<199)&(np.abs(y)<181))*1.)
N=soil(); S={}
for nm,X in(('real',sky['X']),('open',0*sky['X']),*[(f'flat{h}',flatX(h)) for h in(4,5,6,7,8)]):
    for so in(1,0):
        F=smear(flux(X+N*so)); S[nm,so]=F; q=fit(F,E,W,A); print(nm,'soil',so,'chi2 %.1f dh %.2f floor %.2f'%(q.fun,q.x[0],abs(q.x[1])),flush=True)
q=fit(S['real',1],E,W,U); print('real, flat efficiency maps: %.1f dh %.2f'%(q.fun,q.x[0]))
for k in('EW','UD','NS'): q=fit(S['real',1],E,W,A,mir=k); print('mirror',k,'%.1f'%q.fun)
rr=list(range(-180,180,15)); v=[fit(S['real',1],E,W,A,rot=x).fun for x in rr]; print('circle',dict(zip(rr,np.round(v).astype(int).tolist())),flush=True)
q=fit(S['real',1],E,W,A,rot=None); fl=np.arange(-12,17,3.); w=[fit(S['real',1],E,W,A,rot=x).fun for x in fl]; print('rot free %.1f'%q.fun,q.x.round(2),dict(zip(fl.tolist(),np.round(w,1).tolist())))
np.savez('cells.npz',E=E,W=W)
