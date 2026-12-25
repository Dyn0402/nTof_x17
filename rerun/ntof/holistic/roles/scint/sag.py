"""Gain sag without a population assumption: at the same time since the flash dedicated and parasitic pulses have the same particle mix (triggers are linear in protons), only the rate differs.
Scale factor s that maps the parasitic plastic (wall) spectrum onto the dedicated one, per time slice; sag at zero rate extrapolated linearly in protons. Emulated candidates, full trees. -> sag.csv"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np,glob
SC=['s0','s1','s2','s3']; ED=pd.read_csv('edges.csv'); EP={(r.arm,r.ch):r.T_eq for r in ED[ED.kind=='plastic'].itertuples()}; EW={'A':30,'B':37,'C':40,'D':42}
C=[]
for f in sorted(glob.glob('cand2/*.parquet')):
    c=pd.read_parquet(f,columns=SC+['p1','p2','arm','t','bunch','ppp']); w=c[SC].to_numpy(); c['w']=w.max(1); c['g']=w.argmax(1); c['p']=c[['p1','p2']].max(axis=1); c['bar']=np.where(c.p1>c.p2,1,2); c=c[(c.w>20)&(c.p>60)]; c['sub']=f; C.append(c.drop(columns=SC+['p1','p2']))
C=pd.concat(C); C['ded']=C.ppp>600; C['half']=C.bunch%2; b=C.groupby(['sub','bunch','ded']).ppp.first().reset_index(); print(b.groupby('ded').ppp.agg(['mean','size'])); pm=b.groupby('ded').ppp.mean(); f=pm[True]/(pm[True]-pm[False]); print('extrapolation factor to zero rate',f)
def scale(x,y,lo,hi):
    """s with spectrum(x*s) ~ spectrum(y), shape, chi2 scan"""
    b=np.linspace(lo,hi,31); g=np.arange(.86,1.14,.005); hy=np.histogram(y,b)[0].astype(float); L=[]
    for s in g:
        hx=np.histogram(x*s,b)[0].astype(float); a=hy.sum()/max(hx.sum(),1); L.append(((hy-a*hx)**2/(hy+a*a*hx+1)).sum())
    L=np.array(L); i=int(np.clip(L.argmin(),3,len(g)-4)); p=np.polyfit(g[i-3:i+4]-g[i],L[i-3:i+4],2); return g[i]-p[1]/2/p[0],1/np.sqrt(max(p[0],1)),L.min()
R=[]; TB=[1.2,3,5,8,12,20,35,74]; EWg={(r.arm,r.ch):r.T_eq for r in ED[ED.kind=='wall'].itertuples()}
# error = scale() repeated on 8 disjoint bunch sets -> rms/sqrt(8); this includes the shape-fit noise that the chi2 curvature misses
C['k']=C.bunch%8
def rep(z,col,lo,hi):
    v=[scale(q[col][~q.ded].to_numpy(),q[col][q.ded].to_numpy(),lo,hi)[0] for _,q in z.groupby('k')]; s=scale(z[col][~z.ded].to_numpy(),z[col][z.ded].to_numpy(),lo,hi); return s[0],np.std(v,ddof=1)/np.sqrt(8),s[2]
for ai,a in enumerate('ABCD'):
    c=C[C.arm==ai]
    for lo,hi in zip(TB[:-1],TB[1:]):
        q=c[(c.t>=lo)&(c.t<hi)]
        for bar in(1,2):
            e=EP[a,bar]; z=q[(q.bar==bar)&(q.w>1.1*EW[a])]; s=rep(z,'p',.75*e,3*e); R.append(dict(kind='plastic',ch=f'{a}{bar}',lo=lo,hi=hi,s=s[0],err=s[1],chi2=s[2],n=len(z)))
        z=q[q.p>1.1*EP[a,1]]; s=rep(z,'w',.8*EW[a],3.5*EW[a]); R.append(dict(kind='wall',ch=a,lo=lo,hi=hi,s=s[0],err=s[1],chi2=s[2],n=len(z)))
R=pd.DataFrame(R); R['gain_vs_zero_rate']=1+(R.s-1)*f; R['gain_err']=R.err*f; R.to_csv('sag.csv',index=False)
for v in('gain_vs_zero_rate','gain_err'): print(R.pivot(index=['kind','ch'],columns='lo',values=v).round(3).to_string())
for k,g in R.groupby('kind'): q=g[g.lo>=20]; print(k,'control t>20 ms: chi2 of s=1: %.1f/%d, rms %.4f'%((((q.s-1)/q.err)**2).sum(),len(q),(q.s-1).std()))
