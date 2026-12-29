"""hnorm.py -- T2b: is the flat shape robust if Geant4 is rescaled in every time bin by the measured hydrogen factor h(t)? -> hnorm.csv ; ratio k/h against time"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('times.py').read())
R=[]
for src in('Fe','Cu','Cl','mix'):
    q=tfit(src)
    for p in PER:
        a=q[p]; h=a[:,9]; eh=np.sqrt(a[:,1]**2+a[:,5]**2+a[:,7]**2)/a[:,2]; o0=O['hard',p]
        hh=np.average(h,weights=1/eh**2); s=h/hh                                  # only the time dependence of h
        for nm,f in(('as is',np.ones(nT)),('x h(t)/<h>',s),('x h(t)',h)):
            o=dict(o0); o['m']=o0['m']+o0['g']*(1-f); o['v']=o0['v']+(0 if nm=='as is' else 1)*(o0['g']*eh)**2; x=[chi(o,SH[u],.10)[0] for u in TAU]; b=int(np.argmin(x)); n=Z[f'N_{p}'][0][...,8:24].sum((0,2)); hall=Z[f'H_{p}'][0].sum((0,2)); ok=[u for u,y in zip(TAU,x) if y<x[b]+4]
            R.append(dict(src=src,per=p,norm=nm,miss=o['m'].sum(),tau=TAU[b],t95=f'{min(ok)}-{max(ok)}',best=x[b],t05=x[TAU.index(.5)],t1=x[TAU.index(1)],inv_v=chi(o,inv_v,.1)[0],G4other=chi(o,n,.1)[0],G4hyd=chi(o,hall,.1)[0],const_h=((h-hh)**2/eh**2).sum()))
        if src in('Fe','Cl'):
            n=Z[f'N_{p}'][0][...,8:24].sum((0,2)); k=1+a[:,3]/n; r=k/h; er=r*np.sqrt((eh/h)**2+(a[:,4]**2+a[:,6]**2+a[:,8]**2)/n**2/k**2); m=np.average(r,weights=1/er**2); print(src,p,'k/h',' '.join(f'{u:.2f}+-{v:.2f}' for u,v in zip(r,er)),'mean %.2f +- %.2f chi2 %.1f/8'%(m,(1/er**2).sum()**-.5,((r-m)**2/er**2).sum()),'| h',h.round(2),'eh',eh.round(2))
R=pd.DataFrame(R); R.to_csv('hnorm.csv',index=False); print(R.round(1).to_string())
