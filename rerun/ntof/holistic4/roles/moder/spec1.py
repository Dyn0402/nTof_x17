"""spec1.py -- T1: hydrogen h, extra source k (three shapes), beam edge (lead / no lead / free); 1-9 MeV, 0.5 MeV bins, bars summed, all times; gain, bend and width as nuisances with ref4c's sizes. All targets together. -> spec1.csv"""
import numpy as np,pandas as pd,sys,os,itertools; Z=np.load('cube.npz'); EB=Z['EB']; os.chdir('../photons'); sys.path.insert(0,'.'); import elfit as F; os.chdir('../moder')
from scipy.optimize import least_squares; from scipy.stats import chi2 as C2; from scipy.special import erf
PER=('none','B4C','3He'); c=(EB[1:]+EB[:-1])/2; reb=lambda x:x[:32].reshape(-1,2).sum(1); hd=slice(8,24)
sg=np.mean([np.sqrt(a*a*c+(b*c)**2) for a,b in F.AB],0); ex=sg*np.sqrt(1.15**2-1); W=np.diff(.5*(1+erf((EB[None]-c[:,None])/ex[:,None]/2**.5)),axis=1); W/=W.sum(1)[:,None]; wd=lambda t,q:t+q*(t@W-t)
s=lambda k,i=0:Z[k][i].sum((0,1)); d=lambda k:Z[k].sum((0,1))
def B(p,edge,old=False):
    o='o' if old else ''; h,vh=s(f'H{o}_{p}'),s(f'H{o}_{p}',1); n,v=s(f'N{o}_{p}'),s(f'N{o}_{p}',1); E={'lead':'E_3He' if p=='3He' else 'E_none','nolead':'E_nopb'}.get(edge,'E_none'); e,ve=s(E+o),s(E+o,1); return h,n,e,vh+v+ve
def fit(src,edge='lead',old=False,sys_=.03,nuis=True,lo=0,gfix=None):
    BB={p:B(p,edge,old) for p in PER}; T={None:None,'Fe':F.tmpl('Fe'),'Cl':F.tmpl('Cl'),'Cu':F.tmpl('Cu')}
    fe=edge=='free'
    def model(q,full=False):
        r=[]; g0,b,w=q[-3:] if nuis else (0,0,0)
        for i,p in enumerate(PER):
            h,n,e,v=BB[p]; a=q[(2+fe)*i:(2+fe)*i+2+fe]; x=n if src=='mix' else T[src]*(n[hd].sum()/T[src][hd].sum()); m=a[0]*h+n+(a[2] if fe else 1.)*e+a[1]*x; m=wd(m,w)
            D0=d(f"D_{p}_{'old' if old else '0'}"); G=(.025*g0+.015*b*(c-3)/5) if gfix is None else gfix
            D=D0 if old else D0+(d(f'D_{p}_p')-d(f'D_{p}_m'))/.04*G+(d(f'D_{p}_p')+d(f'D_{p}_m')-2*D0)/2/.0004*G*G
            V=reb(d(f'V_{p}_0')+v)+(sys_*reb(D))**2; r.append(((reb(D)-reb(m))/V**.5)[lo:])
        return np.concatenate(r+([np.array([g0,b,w])] if nuis else []))
    x0=np.r_[np.tile([1.,1.]+([1.] if fe else []),3),[.01,.01,.01] if nuis else []]; R=least_squares(model,x0,diff_step=1e-3); C=np.linalg.pinv(R.jac.T@R.jac); return R,C,3*(16-lo)-3*(2+fe)
if __name__=='__main__':
    O=[]
    for old,edge,src,nu,g in [(True,'lead','mix',False,None),(False,'lead','mix',False,None)]+[(False,e,x,True,None) for e in('lead','nolead','free') for x in('mix','Fe','Cu','Cl')]+[(False,'lead',x,False,G) for x in('mix','Fe') for G in(-.025,.025)]:
        R,C,n=fit(src,edge,old,nuis=nu,gfix=g); m=3 if edge=='free' else 2; sc=max(1,(2*R.cost/n)**.5); q=dict(resp='old' if old else 'tube',edge=edge,extra=src,gainfix=g if g is not None else ('fit' if nu else 0),chi2=2*R.cost,ndf=n,gain=2.5*R.x[-3] if nu else 0)
        for i,p in enumerate(PER):
            J=np.zeros(len(R.x)); h,k=R.x[m*i:m*i+2]; q[f'h_{p}']=h; q[f'eh_{p}']=C[m*i,m*i]**.5*sc; q[f'k_{p}']=1+k; J[m*i]=-(1+k)/h**2; J[m*i+1]=1/h; q[f'koh_{p}']=(1+k)/h; q[f'er_{p}']=(J@C@J)**.5*sc
            if m==3: q[f'edge_{p}']=R.x[m*i+2]
        O.append(q)
    O=pd.DataFrame(O); O.to_csv('spec1.csv',index=False); pd.set_option('display.width',260); pd.set_option('display.max_columns',40); print(O.round(2).to_string())
    # step window content of the best Fe fit, 3He: how much of the excess at 1.8-2.4 is continuum
    for x in('mix','Fe','Cu','Cl'):
        R,C,n=fit(x); w=(EB[:-1]>=1.75)&(EB[:-1]<2.5)
        for i,p in enumerate(PER):
            h,nn,e,_=B(p,'lead'); xx=nn if x=='mix' else F.tmpl(x)*(nn[hd].sum()/F.tmpl(x)[hd].sum()); D=d(f'D_{p}_0'); print(x,p,'1.75-2.5: data-G4 %.0f = H part %.0f + continuum of the extra source %.0f'%((D-h-nn-e)[w].sum(),(R.x[2*i]-1)*h[w].sum(),R.x[2*i+1]*xx[w].sum()),'naive step ratio %.2f'%(D[w].sum()/(h+nn+e)[w].sum()), 'data-other/H %.2f'%((D-nn-e)[w].sum()/h[w].sum()))
