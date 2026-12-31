"""what would describe the residual spectrum: (a) norm, (b) more soft electrons, (c) more scattering in front of the gas (Gaussian, k x 0.25 rad/(p beta)), tested with the width of trigger tracks"""
from p1 import *; from scipy.optimize import minimize; from scipy.stats import poisson
s=s[(s.h1.abs()<60)&s.cl2.abs().lt(.45)&s.ch2.abs().lt(.45)].copy(); g=pd.read_parquet('g4s.parquet'); g=g[(g.c1.abs()<20)&(g.h1.abs()<60)&g.arm2.isin(list('ACD'))]
src=open('g1.py').read(); B=[0,.1,.2,.3,.4,.5,1]; d=np.histogram(s.mxr2,B)[0].astype(float); K=(g.cl2.abs()<.45)&(g.ch2.abs()<.45); r=g[['ru2','rh2']].abs().max(axis=1); e=np.digitize(g.ke2,[.9,1.5]); S0=267.9/g.w[K].sum(); CNT=0
T=[np.histogram(r[K&(e==i)],B,weights=g.w[K&(e==i)])[0]*S0 for i in range(3)]; nl=lambda mu:-poisson.logpmf(d,np.maximum(mu,.1)).sum(); c2=lambda mu:((d-mu)**2/mu).sum()
print('data',d,'Geant4 (own, scaled to the absolute 268)',sum(T).round(1)); a=minimize(lambda p:nl(abs(p[0])*sum(T)),[1.2],method='Nelder-Mead'); print('norm only %.2f chi2 %.1f/5'%(a.x[0],c2(a.x[0]*sum(T)))); b=minimize(lambda p:nl(abs(p[0])*T[0]+abs(p[1])*(T[1]+T[2])),[2,1],method='Nelder-Mead'); print('soft x %.2f, others x %.2f chi2 %.1f/4'%(*abs(b.x),c2(abs(b.x[0])*T[0]+abs(b.x[1])*(T[1]+T[2]))),'soft pairs added %.0f'%((abs(b.x[0])-1)*T[0].sum()))
# extra scattering on the true slopes: all electrons, also the steep ones (|T| < 1 in the sample needs g1 output without the gate)
if 0: pass
w4=pd.read_parquet('g4w.parquet'); w4=w4[(w4.c1.abs()<20)&(w4.h1.abs()<60)&w4.arm2.isin(list('ACD'))]
pb=w4.ke2*(w4.ke2+1.022)/(w4.ke2+.511); rg=np.random.default_rng(2)
for k in (0,.3,.5,.7,1.,1.4):
    H=np.zeros(6)
    for _ in range(5): sg=k*.25/pb*(1+w4[['tl2','th2']].abs().max(axis=1).clip(upper=1)**2); u=w4.tl2+sg*rg.normal(size=len(w4)); v=w4.th2+sg*rg.normal(size=len(w4)); ok=(u.abs()<.5)&(v.abs()<.5)&(w4.cl2.abs()<.45)&(w4.ch2.abs()<.45); R=np.maximum((u-w4.cl2).abs(),(v-w4.ch2).abs()); H+=np.histogram(R[ok],B,weights=w4.w[ok])[0]*S0/5
    a=minimize(lambda p:nl(abs(p[0])*H),[1.2],method='Nelder-Mead'); print('extra scattering k %.1f (foils and air x %.2f): norm %.2f chi2 %.1f/4, extra slope error of a 5 MeV electron %.0f mrad'%(k,1+k*k,a.x[0],c2(a.x[0]*H),k*.25/5.2*1e3),(a.x[0]*H).round(0))
