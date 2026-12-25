"""q2.py -- 12-25 ms: capture share of the tracked events (live-time corrected rate, 12B + cosmics fitted at >= 25 ms) -> same-chamber second-track fraction of the capture part; Geant4 at the measured edges (scint 12:19) with their spread."""
from lib import *; import sys; sys.path.insert(0,H+'../../../../PycharmProjects'); from sept26_prelim_analysis import same_chamber_g4 as G; from pathlib import Path; from scipy.optimize import curve_fit
T=pd.read_parquet('cache/ev_beam.parquet'); L=pd.read_csv('../trigger/livetime.csv'); L=L[L.lo>=5]; D=pd.read_csv('dt0_fit_b.csv'); R=[]
liv=L.groupby(['lo','hi']).live_ms.sum()          # summed live ms, all bunches
if (liv<100).all(): liv=liv*1
e=np.r_[[x[0] for x in liv.index],74.]; lv=liv.to_numpy(); mid=(e[1:]+e[:-1])/2; wid=np.diff(e)
print('live ms total',lv.round(0)); LAM=29.14
for a in 'AC':
    n=np.histogram(T.ms[T.arm==a],e)[0]; r=n/lv; er=np.sqrt(n)/lv; m=e[:-1]>=25; f=lambda t,A,c:A*np.exp(-t/LAM)+c
    p,cv=curve_fit(f,mid[m],r[m],sigma=er[m]+.01*r[m],p0=[r[m][0]*2,.0]); b12=p[0]*np.exp(-mid/LAM); cos=p[1]
    for w in D[(D.arm==a)&D.win.isin(['8-10','10-12','12-14','14-16','16-20','20-25','12-25'])].itertuples():
        lo,hi=map(int,w.win.split('-')); k=(e[:-1]>=lo)&(e[1:]<=hi+1) if lo!=16 else (e[:-1]>=16)&(e[1:]<=20); N=n[k].sum(); late=((b12+cos)*lv)[k].sum(); s=late/N; ds_=.02*s
        F=D[(D.arm==a)&(D.win=='25-76')].iloc[0]; fc=(w.prompt-s*F.prompt)/(1-s); er_=np.sqrt(w.prompt_err**2+(s*F.prompt_err)**2+((F.prompt-fc)*ds_)**2)/(1-s); R.append(dict(arm=a,win=w.win,share_12B=s,prompt=w.prompt,capture_pairs=fc,err=er_))
R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv('q2_data.csv',index=False)
Q0,_=G.load(Path('/media/ucla/work/ntof_pass2/g4lib2/parts_lib')); Q0=Q0[(Q0.w_max-Q0.w_min)>=20]; print(Q0.cap.value_counts().to_dict()); Q=[]
for arm in range(4):
    Ro=G.frame(Q0,arm)[0]; q=Q0[Q0.arm==arm].copy(); d=np.c_[q.px0,q.py0,q.pz0]@Ro.T; q=q[(abs(d[:,0]/d[:,2])<.5)&(abs(d[:,1]/d[:,2])<.5)]; Q.append(q)
Q=pd.concat(Q); O=[]
for lab,w,p in (('A edges',.315,2.95),('C edges',.32,2.29),('A -10%',.28,2.65),('A +10%',.35,3.25),('C -10%',.29,2.06),('C +10%',.35,2.52)):
    for cap,m0 in (('capsule',Q.cap.astype(str).str.contains('elsewhere')==False),('elsewhere',Q.cap.astype(str).str.contains('elsewhere'))):
        q=Q[m0&(Q.wall_bar_eV>=w*1e6)&(Q.plas_bar_eV>=p*1e6)]; s=q.groupby(['file','event','arm']).size(); k=(s>=2).sum(); O.append(dict(edges=lab,source=cap,tracked=len(s),true_second=100*k/len(s),err=100*k**.5/len(s)))
O=pd.DataFrame(O); print(O.round(2).to_string()); O.to_csv('q2_g4.csv',index=False)
