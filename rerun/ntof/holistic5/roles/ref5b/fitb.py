"""fitb.py -- own joint fit, aluminium free, tied or fixed; per target or common. -> fitb.csv"""
import numpy as np,pandas as pd,os,sys
from scipy.optimize import least_squares
M=np.load('mycube.npz'); C=np.load('../direct/cube2.npz'); mon=C['mon'][:,None]; PER=('none','B4C','3He'); reb=lambda x:x[...,:24].reshape(x.shape[0],-1,2).sum(-1); c=np.arange(1.25,7,.5)
here=os.getcwd(); os.chdir('../../holistic4/photons'); sys.path.insert(0,'.'); import elfit as EF; os.chdir(here)
TP={e:(lambda t:t.reshape(-1,2).sum(1)/t[8:24].sum())(EF.tmpl(e)[:24]) for e in('Fe','Cu','Cl')}
def fit(src='Fe',al=None,al_w='W',common=True,q=slice(3,9),edge='lead',u=0,g0=None,L=None,sys_=.03,targets=PER,H1=False):
    """al: None = Al shares H; number = absolute factor on direct Al (wandered Al x W); 'free' = one free common factor"""
    # x: P3 W H3 L A g3 bend
    fx={}; 
    if H1: fx.update({4:1,5:1,6:1})
    if common and not H1: fx.update({5:0,6:0})
    if al!='free': fx[8]=0 if al is None else al
    if g0 is not None: fx.update({9:g0,10:g0,11:g0})
    if L is not None: fx[7]=L
    for i,p in enumerate(PER):
        if p not in targets: fx[i]=1; fx[9+i]=0; 
        if p not in targets and not(common): fx[4+i]=1
    x0=np.array([1.2,1.8,1.3,.5,2.5,2.5,2.5,1,1,0,0,0,0.]); free=[i for i in range(13) if i not in fx]
    def full(y):
        x=x0.copy(); 
        for i,v in fx.items(): x[i]=v
        x[free]=y
        if common and not H1: x[5]=x[6]=x[4]
        return x
    def res(y,out=False):
        x=full(y); r=[]; O={}
        for i,p in enumerate(PER):
            if p not in targets: continue
            g,v=M[p][u,0],M[p][u,1]; e=M['E_nopb' if edge=='E_nopb' else('E_3He' if p=='3He' else 'E_none')][u].sum((1,2)); P,W,H=x[i],x[3],x[4+i]
            pw=np.array([P,W])[:,None,None]; h=(pw*g[0]).sum(0); o=(pw*g[2]).sum(0); a=(pw*g[1]).sum(0) if al is None else x[8]*g[1,0]+W*g[1,1]
            base=o+(a if al is None else 0); 
            ext=(H-1)*(base if src=='mix' else np.outer(base[:,4:].sum(1),TP[src]))
            m=(h+o+a+ext)*mon+x[7]*e[0]; vm=((1.5**2*v[0,0]+.36*v[0,1])+4*(1.5**2*v[1:,0].sum(0)+.36*v[1:,1].sum(0)))*mon**2+e[1]
            d=reb(C['D_'+p]); d=d+reb(C['S_'+p])*(.025*x[9+i]+.015*x[12]*(c-3)/5); z=(d-m)/np.sqrt(reb(C['V_'+p])+vm+(sys_*reb(C['D_'+p]))**2); r.append(z[q].ravel()); O[p]=(d,m,z,(h*mon,a*mon,o*mon,ext*mon,x[7]*e[0]))
        r=np.r_[np.concatenate(r),(x[9:13] if g0 is None else x[12:13]),(x[7]-1)/.15]; return (r,O) if out else r
    s=least_squares(res,x0[free],bounds=([-5. if i>=9 else 0. for i in free],[15.]*len(free)),diff_step=1e-3); C_=np.linalg.pinv(s.jac.T@s.jac); er=np.zeros(13); er[free]=np.sqrt(np.diag(C_)); return full(s.x),er,2*s.cost,len(s.fun)-len(free),res(s.x,True)[1]
if __name__=='__main__':
    R=[]; F=lambda x,e:f'{x:.2f}+-{e:.2f}'
    def add(lab,**k): x,e,ch,n,O=fit(**k); R.append(dict(model=lab,**{a:str(b) for a,b in k.items() if a not in('q','targets')},q=str(k.get('q',slice(3,9)).start),t=','.join(k.get('targets',PER)),chi2=round(ch,1),ndf=n,P=' '.join(f'{v:.2f}' for v in x[:3]),W=F(x[3],e[3]),H=' '.join(F(x[4+i],e[4+i]) for i in((0,1,2) if not k.get('common',True) else(0,))),L=F(x[7],e[7]),Al=F(x[8],e[8]),g=' '.join(f'{2.5*v:.1f}' for v in x[9:12]))); return O
    for src in('Fe','Cu','Cl','mix'):
        add('H=1',src=src,H1=True) if src=='Fe' else None
        add('H all non-H common',src=src); add('H all per target',src=src,common=False)
        for al in(.3,.6,1.,1.5): add('Al fixed, others common',src=src,al=al)
        for al in(.6,1.): add('Al fixed, others per target',src=src,al=al,common=False)
        add('Al free, others common',src=src,al='free')
        for t in PER: add('Al fixed, one target',src=src,al=1.,targets=(t,),common=False)
    for src in('Fe','mix'):
        for u in(0,1):
            for g0 in(-1,0,1):
                add('scale fixed',src=src,g0=g0,u=u); add('scale fixed, Al 1',src=src,g0=g0,u=u,al=1.)
        add('no lead',src=src,al=1.,edge='E_nopb'); add('no lead',src=src,edge='E_nopb'); add('from 1 ms',src=src,al=1.,q=slice(0,9)); add('from 1 ms',src=src,q=slice(0,9))
    R=pd.DataFrame(R).fillna(''); R.to_csv('fitb.csv',index=False); pd.set_option('display.width',280); pd.set_option('display.max_rows',200); print(len(R)); print(R.to_string())
