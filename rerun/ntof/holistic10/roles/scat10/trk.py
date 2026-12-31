"""track found given a wall hit of the second chamber, trigger line < 20 mm from the axis; every 5th sub-run (all wall hits, wh_*) ; data against Geant4 (own full decays + r2/u2) with the efficiencies used"""
import numpy as np,pandas as pd,glob,sys,os; H=os.getcwd(); R9='../../holistic9/refpair9/'
t=pd.concat([pd.read_parquet(R9+f'wn_{i}.parquet') for i in range(4)]); w=pd.concat([pd.read_parquet(R9+f'wh_{i}.parquet') for i in range(4)]); t=t[t.y1.notna()]
z0=dict(AB=22.,AD=10.,BC=-8.5,CD=-6.); w=w[~(w.arm1+w.arm2).isin(['AC','CA','BD','DB'])]; w['l']=[y-x+(z0[a+b] if a<b else -z0[b+a]) for x,y,a,b in zip(w.y1,w.y,w.arm1,w.arm2)]
runs=set(t.run); s=pd.read_parquet('../slope10/sec.parquet'); s=s[s.run.isin(runs)&~s.graz]; print('sub-runs',len(runs),'triggers <20 mm',(t.c<20).sum())
O=[]
for cut,(lo,hi) in {'<20':(0,20),'all':(0,1e9)}.items():
    x=w[(w.c>=lo)&(w.c<hi)&(w.mv>12)]
    for a in 'ABCD':
        q=x[x.arm2==a]; on=q[q.l.abs()<6].drop_duplicates(['run','event_id','arm1']); off=q.l.abs().between(100,900).sum()*12/1600; z=s[(s.arm2==a)&(s.c1.abs()>=lo)&(s.c1.abs()<hi)&(s.ms>=26)&(s.mv2>12)]; m=on.merge(z[['run','event_id','arm1','mv2']].drop_duplicates(['run','event_id','arm1']),on=['run','event_id','arm1'],how='left'); n=len(on)-off; k=m.mv2.notna().sum(); O.append(dict(trig=cut,arm2=a,nt=((t.c>=lo)&(t.c<hi)&t.arm1.isin(list('BD' if a in 'AC' else 'AC'))).sum(),walls=n,ew=len(on)**.5,tracks=k,alltr=len(z),share=k/n,es=np.sqrt(k/n*(1-k/n)/n),med_mV=on.mv.median()))
O=pd.DataFrame(O); print(O.round(3).to_string()); O.to_csv('trk_data.csv',index=False)
