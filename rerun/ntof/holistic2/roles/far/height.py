"""height.py -- height of the entry point of late A-C crossers (tracks in both chambers): line through the two gap entries, extrapolated to the plastic of the entry arm (|z| = 420 mm).  Data minus beam-off cosmics (cosref), against plastic-born Geant4 (acscat, flat birth) with birth weights flat or rising with y (geant: top/bottom fifth 3.5).  -> height.csv"""
import numpy as np,pandas as pd,glob
b=np.arange(-250,251,50); J=pd.read_parquet('cache/cross.parquet'); K=dict(A=(38.55,42.87),C=(71.22,68.25)); LT=pd.read_csv('live.csv').live_s.sum(); TC=300.6*20
o=pd.read_parquet('cache/cosref.parquet'); print('cosref subs',o['sub'].nunique())
q=pd.concat([pd.read_parquet(f).assign(file=f) for f in sorted(glob.glob('../../holistic/acscat/sim/pl?.parquet'))]); q=q[(q.w_max-q.w_min)>=20].sort_values('ke0',ascending=False).drop_duplicates(['file','event','arm']); s=q[q.arm==2].merge(q[q.arm==3],on=['file','event'],suffixes=('A','C')); R=[]
def ye(x,e,s=''): t=(x['p0_yA']-x['p0_yC'])/(x['p0_zA']-x['p0_zC']); return x['p0_yA']+t*((420 if e=='A' else -420)-x['p0_zA'])
s=s.rename(columns={f'g{c}0{a}':f'p0_{c}{a}' for c in 'xyz' for a in 'AC'})
r=np.interp   # rising profile: exponential with top/bottom fifth = 3.5 over the plastic height +-250
lam=400/np.log(3.5)
for e,x,sg in(('A','C',-1),('C','A',1)):
    own=J.ownA|J.ownC; d=J[J.cross&own&(J['T']*sg>.6)&(J.pmvA>.65*np.mean(K['A']))&(J.pmvC>.65*np.mean(K['C']))&(J.sl.abs()<200)]; y=ye(d,e); h=np.histogram(y,b)[0]
    z=s[(np.sign(s.vtx_zA)==(1 if e=='A' else -1))&(s['wall_bar_eVA']>.24e6)&(s['wall_bar_eVC']>.24e6)&(s.plas_bar_eVA>.65e6)&(s.plas_bar_eVC>.65e6)]; z=z[((z.plas_bar_eVA>2.8e6)|(z.plas_bar_eVC>2.8e6))]; ys=ye(z,e)
    f=np.histogram(ys,b,weights=z['wt'+e])[0]; u=np.histogram(ys,b,weights=z['wt'+e]*np.exp(ys/lam))[0]; f2=np.histogram(ys,b,weights=z['wt'+e]**2)[0]
    R.append(pd.DataFrame(dict(entry=e,y=(b[1:]+b[:-1])/2,data=h,flat=f/f.sum()*h.sum(),e_sim=f2**.5/f.sum()*h.sum(),rising=u/u.sum()*h.sum())))
    print(e,'n',len(d),'sim',len(z),'mean y data %.1f+-%.1f flat %.1f+-%.1f rising %.1f'%(y.mean(),y.std()/len(y)**.5,np.average(ys,weights=z['wt'+e]),ys.std()/len(ys)**.5,np.average(ys,weights=z['wt'+e]*np.exp(ys/lam))))
    # slope: exponent k with top/bottom ratio free
    best=[]
    for t in np.linspace(-1,2,61):
        w=np.histogram(ys,b,weights=z['wt'+e]*np.exp(ys*t/400))[0]; w=w/w.sum()*h.sum(); k=h>10; best.append(((h-w)**2/(h+(f2/f**2*w**2)))[k].sum())
    t=np.linspace(-1,2,61); best=np.array(best); i=best.argmin(); ok=t[best<best.min()+max(1,best.min()/7)]; print('   best top/bottom fifth %.2f (%.2f-%.2f), chi2 %.1f; flat %.1f; rising 3.5: %.1f'%(np.exp(t[i]),np.exp(ok[0]),np.exp(ok[-1]),best[i],best[np.argmin(abs(t))],best[np.argmin(abs(t-np.log(3.5)))]))
R=pd.concat(R); R.to_csv('height.csv',index=False); print(R.round(0).to_string())
