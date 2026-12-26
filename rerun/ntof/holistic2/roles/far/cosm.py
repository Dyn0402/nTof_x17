"""cosm.py -- normalisation of the cosmics.  (1) beam-off gated single tracks per second against the constant of a*exp(-t/29.14 ms)+c in beam-on, per class; (2) the class above the 12B end point (plastic > 16 MeV) per live second against time; (3) even/odd runs.  Live time: live.csv, bins to 74 ms."""
import numpy as np,pandas as pd,csv; from collections import Counter
L=pd.read_csv('live.csv'); e=np.r_[L.lo,L.hi.iloc[-1]]; T=L.live_s.to_numpy(); m=(e[1:]+e[:-1])/2
reg=[r for r in csv.DictReader(open('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv')) if r['rclass']=='cosmic' and int(r['run'])>=83 and r['excluded']!='True' and r['clean_beam_off']=='True' and r['beam_state']=='none']; tags={r['tag']:int(r['run']) for r in reg}; TC=300.6*len(tags)
G=pd.read_parquet('../../holistic/tracks/cache/trg.parquet',columns=['tag','is_flash'],filters=[('tag','in',list(tags))]); n=G.groupby('tag').size(); print('beam-off tags',len(tags),'DREAM triggers with a hit per s %.2f'%(len(G)/TC),'per tag quantiles',(n/300.6).quantile([0,.05,.5,.95,1]).round(2).tolist())
K={'A':(38.55,42.87),'C':(71.22,68.25),'D':(45.64,58.01)}
R=[]
for a in 'ACD':
    d=pd.read_parquet(f'cache/base_{a}.parquet',columns=['run','ms','s','own','pmv','pb','tany','yc','opmv','owmv']); o=pd.read_parquet(f'cache/off_trk_{a}.parquet'); o=o[o.tag.isin(tags)]; d['P']=d.pmv/np.array(K[a])[d.pb.clip(0,1)]
    cl={'all':(d.s.abs()>=0,o.s.abs()>=0),'point |s|<30':(d.s.abs()<30,o.s.abs()<30),'far |s|>60':(d.s.abs()>60,o.s.abs()>60),'far |s|>100':(d.s.abs()>100,o.s.abs()>100),'far |s|>100, |yc|>150':((d.s.abs()>100)&(d.yc.abs()>150),(o.s.abs()>100)&(o.yc.abs()>150)),'far, plastic>16':((d.s.abs()>60)&(d.P>16),None),'all, plastic>16':(d.P>16,None)}
    for k,(b,c) in cl.items():
        for par in ('all','even','odd') if k.startswith('far |s|>60') else ('all',):
            bb=b&((d.run%2==0) if par=='even' else (d.run%2==1) if par=='odd' else True); h=np.histogram(d.ms[bb],e)[0]; u=m>32
            X=np.c_[np.exp(-m/29.14)*T,T]; w=1/np.sqrt(np.maximum(h,1)); A=(X*w[:,None])[u]; y=(h*w)[u]; cv=np.linalg.inv(A.T@A); p=cv@A.T@y; chi=((y-A@p)**2).sum(); s0=c.sum()/TC if c is not None else np.nan; R.append(dict(arm=a,cls=k,runs=par,n=h.sum(),const_fit=p[1],e=cv[1,1]**.5,beam_off=s0,eoff=c.sum()**.5/TC if c is not None else np.nan,chi2=chi,dof=u.sum()-2,cosmic_n=s0*T.sum(),rates=(h/T).round(3)[[0,3,6,10]].tolist()))
R=pd.DataFrame(R); print(R.round(4).to_string()); R.to_csv('cosm.csv',index=False); print('live s',T.sum())
