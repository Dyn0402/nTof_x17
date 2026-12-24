"""Same unmixing for the same-chamber track pair fraction: f(t)=sum Q_k f_k + accidentals. Cosmic f from the beam-off runs."""
import pandas as pd,numpy as np,glob
from scipy.optimize import lsq_linear
B=np.r_[10,11,12,13,14,15,16,18,20,22,25,28,32,36,40,45,50,55,60,66,72]; n=len(B)-1
c=pd.read_csv('../data/clock.csv'); c=c[(c.TD==.3)&(c.lo>=9)]; tm=(c.lo+c.hi)/2; l=c.lo>=39
H=np.zeros(n)
for f in glob.glob('/media/ucla/work/ntof_pass2/ana/trigtime/trigtime_*.parquet'):
    if 'run_79_' in f or 'run_81_' in f: continue
    d=pd.read_parquet(f,columns=['bunch','is_flash','t_dream_ns']); H+=np.histogram(d[d.bunch>0].t_dream_ns.dropna()/1e6,B)[0]
E=pd.read_parquet('/media/ucla/work/ntof_pass2/ana/same_chamber/events_tof_pass1.parquet'); E['ms']=E.tof/1e6
for lab,sc_ in (('nominal',1.),('B +5%',1.05),('B -5%',.95)):
  for beta in (0,.1,.2):
    b=np.average((c.kHz-.025)[l]*np.exp(tm[l]/29.14),weights=c.k[l])*sc_
    T=np.array([(lo+hi)/2 for lo,hi in zip(B[:-1],B[1:])]); R=np.exp(np.interp(np.log(T),np.log(tm),np.log(c.kHz)))*1e3; sb=b*1e3*np.exp(-T/29.14)/R; sk=25/R; sc=1-sb-sk
    for a,fk in (('A',.026),('C',.0231)):
        e=E[E.arm==a]; N=np.histogram(e.ms,B)[0]; k=np.histogram(e.ms[e.n>=2],B)[0]; S=np.c_[sc,sb,sk]; y=N/H; w=np.sqrt(N)/H+.005*y; p=lsq_linear(S/w[:,None],y/w,bounds=(0,np.inf)).x; p[2]=min(p[2],p[1]) ; Q=S*p; Q/=Q.sum(1)[:,None]
        er=np.sqrt(k)/N; yy=k/N-Q[:,2]*fk-beta/100*R/7000; X=Q[:,:2]/er[:,None]; r=np.linalg.lstsq(X,yy/er,rcond=None)[0]; C=np.linalg.inv(X.T@X); chi=((yy/er-X@r)**2).sum()
        print(f'{lab:8s} acc(7kHz)={beta}% {a} tracked/trigger C,B={p[0]:.3f},{p[1]:.3f}  f_capture={r[0]*100:.2f}+-{C[0,0]**.5*100:.2f}%  f_12B={r[1]*100:.3f}+-{C[1,1]**.5*100:.3f}%  chi2 {chi:.0f}/{n-2}')
