"""capx.py [simtrk file] -- x of the capture tracks against x of the late 12B tracks on the capsule plane (z view is blind in A and C), data: my own fit. Bins of 5 mm, |px| < 60 mm; window minus the late part (scaled by the late fit of rates.csv) = capture template(shift) + parabola. px is relative to the median of the late tracks (|px| < 40). Template: Geant4 capture tracks with the measured errors, relative to the median of the Geant4 12B tracks made the same way, so shift 0 = Geant4 is right on the distance slow - fast. -> capx.csv"""
import sys,os,numpy as np,pandas as pd; C4='/media/ucla/work/ntof_pass2/holistic4/captrk/'; ME=os.getcwd()+'/'; os.chdir(C4); sys.path.insert(0,C4); from rates import *; import height as HT
RT=pd.read_csv('rates.csv').query("half=='all' and sel=='all'"); D=pd.read_csv('den.csv'); XB=np.arange(-60,61,5.); xc=(XB[1:]+XB[:-1])/2; md=lambda x,c:np.median(x[abs(x-c)<40])
def med(x):
    c=np.median(x[abs(x+12)<60])
    for _ in range(4): c=md(x,c)
    return c
def tmpl(f,a): c,_,_=HT.simh(f,a,8); return c.x.to_numpy()
d=pd.read_parquet('trk.parquet',columns=['tag','event_id','arm','x_local','tanx','ms','nrun','intensity_e10','trig_this_arm','point_like','q_total']); d=d[(d.arm!='D')&d.trig_this_arm&~d.point_like&(d.intensity_e10>50)]; O=[]
for a in 'AC':
    b=tmpl('simb12.parquet',a); b0=med(b); g=d[d.arm==a].sort_values('q_total',ascending=False).drop_duplicates(['tag','event_id']); px=(g.x_local-ZM*g.tanx).to_numpy(); L=g.ms.between(40,74).to_numpy(); l0=med(px[L]); px=px-l0; de=(g.intensity_e10>=600).to_numpy(); ms=g.ms.to_numpy(); w=np.zeros(len(g))
    for k,m in (('ded',de),('par',~de)): w[m]=1/live(k,ms[m])[0]/eff(a,k,ms[m])[0]
    Pc={k:D[(D.arm==a)&(D.cls==k)].drop_duplicates('odd').protons.sum()/7e12 for k in ('ded','par')}; r=RT[RT.arm==a]; LL=(ms>34)&(ms<74); hl=np.histogram(px[LL],XB,weights=w[LL])[0]; nl=w[LL].sum()
    for f in sys.argv[1:] or ['simtrk.parquet']:
        c=tmpl(f,a)-b0; cm=med(c+0.)
        for lo,hi in ((5,8),(8,12),(12,16),(5,16)):
            for h in ('all','even','odd'):
                m=(ms>lo)&(ms<hi)&((g.nrun.to_numpy()%2==(h=='odd')) if h!='all' else True); fr=1. if h=='all' else w[LL&(g.nrun.to_numpy()%2==(h=='odd'))].sum()/nl; s=r[(r.lo>=lo)&(r.hi<=hi)]; late=sum((s.late*(s.hi-s.lo))*s.cls.map(Pc))*fr; y=np.histogram(px[m],XB,weights=w[m])[0]-hl/nl*late; ev=np.sqrt(np.histogram(px[m],XB,weights=w[m]**2)[0]+hl*(late/nl)**2+(.01*hl/nl*late)**2); S=np.arange(-10,10.1,.5); q=[]
                for sh in S: t=np.histogram(c+sh,XB)[0]/len(c); A=np.c_[t,np.ones(len(xc)),xc/50,(xc/50)**2]/ev[:,None]; p=np.linalg.lstsq(A,y/ev,rcond=None)[0]; q.append(((y/ev-A@p)**2).sum())
                q=np.array(q); i=int(np.clip(q.argmin(),4,len(S)-5)); k=np.polyfit(S[i-4:i+5],q[i-4:i+5],2); v=-k[1]/2/k[0]; e=k[0]**-.5*max(1,(q.min()/(len(xc)-5))**.5); O.append(dict(sim=os.path.basename(f),arm=a,lo=lo,hi=hi,half=h,g4_cap_minus_b12=cm,shift=v,e=e,data_cap_minus_b12=cm+v,chi2=q.min()))
O=pd.DataFrame(O); O.to_csv(ME+'capx.csv',index=False); print(O.round(2).to_string())
