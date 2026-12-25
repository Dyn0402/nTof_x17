"""thru.py -- particles that cross two opposite chambers (A-C) on one line: rate against time since flash with the beam-off rate subtracted, lifetime, which walls and plastics fire."""
import numpy as np,pandas as pd,csv
from scipy.optimize import curve_fit
reg=[r for r in csv.DictReader(open('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv')) if r['rclass']=='cosmic' and int(r['run'])>=83 and r['excluded']!='True' and r['clean_beam_off']=='True' and r['beam_state']=='none']; tags={r['tag'] for r in reg}; TC=300.6*len(tags)
c=['tag','ev','cosmic','run','ms','s','p0_x','p0_y','p0_z','d_x','d_y','d_z','q_total','tanx']
A,C=[pd.read_parquet(f'cache/far_{a}.parquet',columns=c+[f'wall_{a}',f'coinc_{a}']) for a in 'AC']
M=A.merge(C,on=['tag','ev'],suffixes=('A','C')); k=(-239.6-M.p0_zA)/M.d_zA; M['mx']=M.p0_xA+k*M.d_xA-M.p0_xC; M['my']=M.p0_yA+k*M.d_yA-M.p0_yC
M['dax']=M.d_xA/M.d_zA-M.d_xC/M.d_zC; M['day']=M.d_yA/M.d_zA-M.d_yC/M.d_zC; M['ms']=M.msA; M['cosmic']=M.cosmicA
M['col']=(M.mx.abs()<60)&(M.my.abs()<60)&(M.dax.abs()<.2)&(M.day.abs()<.25); M['far']=(M.sA.abs()>40)
sb=(M.mx.abs().between(100,220))&(M.my.abs().between(100,220))
M.to_parquet('cache/thru.parquet'); nb=259344
print('beam-off live',TC/3600,'h, collinear',M[M.col&M.tagA.isin(tags)].shape[0] if 'tagA' in M else M[M.col&M.tag.isin(tags)].shape[0])
e=np.array([5,8,12,16,20,25,30,35,40,45,50,55,60,65,70,74.]); 
for n,sel in (('all',M.col),('line misses the capsule by > 40 mm',M.col&M.far),('line passes within 30 mm',M.col&(M.sA.abs()<30))):
    rc=(sel&M.tag.isin(tags)).sum()/TC; b=M[sel&~M.cosmic]; h=np.histogram(b.ms,e)[0]; w=np.diff(e); cs=rc*nb*w*1e-3; r=(h-cs)/w; er=np.sqrt(h+(.05*cs)**2)/w
    print(n,'cosmic rate %.4f /s'%rc); print(pd.DataFrame(dict(t0=e[:-1],n=h,cosmics=cs.round(1),rate=r.round(1),err=er.round(1))).T.to_string(header=False))
    m=e[:-1]>=25; x=(e[:-1]+w/2)[m]; f=lambda t,a,tau:a*np.exp(-t/tau); p,cv=curve_fit(f,x,r[m],p0=(500,29),sigma=er[m]); print('  tau >= 25 ms: %.1f +- %.1f ms, chi2 %.1f/%d'%(p[1],cv[1,1]**.5,(((r[m]-f(x,*p))/er[m])**2).sum(),m.sum()-2))
b=M[M.col&M.far&~M.cosmic&(M.ms>=25)]; 
for c in ('wall_A','wall_C','coinc_A','coinc_C'): print(c,round(b[c].mean(),3),end='  ')
print('both coinc',(b.coinc_A&b.coinc_C).mean().round(3),'n',len(b)); print('angle match s68 dax,day',[(b[x].quantile(.84)-b[x].quantile(.16))/2 for x in('dax','day')],'cosmic',[(M[M.col&M.cosmic&M.far][x].quantile(.84)-M[M.col&M.cosmic&M.far][x].quantile(.16))/2 for x in('dax','day')])
print('slope |d_y/d_z| median beam',(b.d_yA/b.d_zA).abs().median(),'cosmic',(M[M.col&M.cosmic&M.far].d_yA/M[M.col&M.cosmic&M.far].d_zA).abs().median())
print('charge median A, C beam',b.q_totalA.median(),b.q_totalC.median(),'cosmic',M[M.col&M.cosmic].q_totalA.median(),M[M.col&M.cosmic].q_totalC.median())
