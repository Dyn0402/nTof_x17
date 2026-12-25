import numpy as np,pandas as pd; from scipy.optimize import curve_fit
nb=259344; M=pd.read_parquet('cache/thru.parquet'); M=M[M.col&~M.cosmic&(M.ms>=26)]; e=np.arange(26,77,5.); w=np.diff(e); m=(e[1:]+e[:-1])/2; ht=np.histogram(M.ms,e)[0]; T=ht-.159e-3*nb*w; et=np.sqrt(ht)
lin=lambda t,a,b:a*(1+b*(t-50)/25)
N={}
for a in 'AC':
    d=pd.read_parquet(f'cache/far_{a}.parquet',columns=['ms','s','cosmic','run']); d=d[~d.cosmic&(d.run>=84)]; n=np.histogram(d.ms[d.s.abs()<30],e)[0]; fr=np.histogram(d.ms[d.s.abs()>60],e)[0]; c={'A':.7183*.6877,'C':.6194*.6841}[a]*nb*w*1e-3; N[a]=n
    for nm,y,ey in (('through-going',T,et),('far',fr-c,np.sqrt(fr))):
        p,cv=curve_fit(lin,m,y/n,p0=(.05,0),sigma=ey/n,absolute_sigma=True); r=y/n; tau=1/(1/29.14-(-p[1]/25)*-1) if 0 else None; print(a,nm,'/ capsule tracks',r.round(4),'at 50 ms %.4f +- %.4f, relative slope per 25 ms %+.3f +- %.3f'%(p[0],cv[0,0]**.5,p[1],cv[1,1]**.5),'chi2',round((((r-lin(m,*p))/(ey/n))**2).sum(),1),len(m)-2)
a=pd.read_parquet('cache/anom_A.parquet'); a=a[~a.cosmic&(a.ms>=25)]; print(a.groupby('cl').apply(lambda g:pd.Series(dict(n=len(g),bad=(g.tag=='260810_04H59_010').mean(),edge=(g.x_local.abs()>130).mean(),corner=((g.x_local-197).abs().lt(12)&(g.y_local-178).abs().lt(15)).mean(),far=(g.dca_source_mm>60).mean()))).round(3).to_string())
