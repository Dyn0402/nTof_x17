"""stab2.py -- chi2 against a constant, excess scatter in per cent, steps, splits. -> stab_summary.csv, stab_split.csv"""
import numpy as np,pandas as pd
from scipy.stats import chi2 as X2
from scipy.optimize import brentq
D=pd.read_csv('stab_run.csv'); D=D[D.run>=84]; ep=lambda d:np.where(d<'08-07','a','b')
def con(y,e):
    w=1/e**2; m=(w*y).sum()/w.sum(); c=(w*(y-m)**2).sum(); return m,w.sum()**-.5,c
def exc(y,e):     # maximum-likelihood extra scatter, with 68 % interval
    s=np.r_[0,np.geomspace(1e-5,.3,600)]*abs(np.mean(y)); L=[]
    for q in s: v=e**2+q*q; m=(y/v).sum()/(1/v).sum(); L.append(-.5*((y-m)**2/v+np.log(v)).sum()-.5*np.log((1/v).sum()))
    L=np.array(L); i=L.argmax(); k=s[L>L.max()-.5]; return s[i],k.min(),k.max()
O=[]; S=[]
for (q,a),d in D[D.split=='all'].groupby(['q','arm']):
    d=d.dropna(subset=['y','e']); d=d[d.e>0]; y,e=d.y.to_numpy(),d.e.to_numpy(); n=len(d)
    if n<10: continue
    m,em,c=con(y,e); x=exc(y,e); od=d.run%2==1; ho=con(y[od],e[od]); he=con(y[~od],e[~od]); xo=exc(y[od],e[od]) if od.sum()>4 else (np.nan,)*3; xe=exc(y[~od],e[~od])
    k=ep(d.date.to_numpy()); r=y.copy(); sa=con(y[k=='a'],e[k=='a']); sb=con(y[k=='b'],e[k=='b']); r=np.where(k=='a',y-sa[0],y-sb[0]); cr=((r/e)**2).sum(); xr=exc(r+m,e)
    t=(d.t0-d.t0.mean())/86400; p=np.polyfit(t,y,1,w=1/np.sqrt(e**2+x[0]**2),cov='unscaled')
    O.append(dict(q=q,arm=a,n=n,mean=m,stat=em,med_err_pct=100*np.median(e)/m,chi2=c,dof=n-1,p=X2.sf(c,n-1),excess_pct=100*x[0]/m,ex_lo=100*x[1]/m,ex_hi=100*x[2]/m,ex_even=100*xe[0]/m,ex_odd=100*xo[0]/m,step_7aug_pct=100*(sb[0]/sa[0]-1),step_err=100*np.sqrt((sa[1]/sa[0])**2+(sb[1]/sb[0])**2),chi2_steps=cr,excess_after_step=100*xr[0]/m,slope_pct_per_day=100*p[0][0]/m,slope_err=100*p[1][0,0]**.5/m,odd_even_pct=100*(ho[0]/he[0]-1) if od.sum() else np.nan,odd_even_err=100*np.hypot(ho[1],he[1])/m))
O=pd.DataFrame(O); O.to_csv('stab_summary.csv',index=False)
for (q,a),g in D.groupby(['q','arm']):
    for s1,s2 in (('ded','par'),('day','night')):
        p=g[g.split==s1].set_index('run'); r=g[g.split==s2].set_index('run'); i=p.index.intersection(r.index); p,r=p.loc[i],r.loc[i]; y=np.log(p.y/r.y); e=np.sqrt((p.e/p.y)**2+(r.e/r.y)**2); k=np.isfinite(y)&np.isfinite(e)&(e>0); y,e=y[k].to_numpy(),e[k].to_numpy()
        if len(y)<5: continue
        m,em,c=con(y,e); x=exc(np.exp(y),e); em2=1/np.sqrt((1/(e**2+x[0]**2)).sum()); S.append(dict(split=f'{s1}/{s2}',q=q,arm=a,runs=len(y),diff_pct=100*m,stat=100*em,chi2=c,dof=len(y)-1,err_with_scatter=100*em2,z=m/em2))
S=pd.DataFrame(S); S.to_csv('stab_split.csv',index=False)
pd.set_option('display.width',250); print(O.drop(columns=['ex_lo','ex_hi','n']).round(3).to_string()); print(S.round(2).to_string())
# arms against each other: differences of trends
for q in ('late triggers per 7e12 p','capture triggers per 7e12 p','tracked per own trigger'):
    z=D[(D.split=='all')&(D.q==q)].pivot(index='run',columns='arm',values='y'); print(q); print((np.log(z).diff().corr()).round(2).to_string()); print((100*np.log(z).std()).round(2).to_dict())
