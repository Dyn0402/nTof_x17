"""second_tracks.py -- late data (>= 25 ms), events with two selected tracks in A or C: are the second tracks at fixed places (noise), do they point at the capsule, and at which separation is the excess over simulated 12B?
Accidental pairs are NOT subtracted here (they are ~0.06 % of the events, team/data)."""
import os,sys,json,numpy as np,pandas as pd,pyarrow.dataset as ds
sys.path.insert(0,os.path.expanduser('~/PycharmProjects/nTof_x17')); from sept26_prelim_analysis import pass1_tracks as P
C=['run','subrun','event_id','arm','t_since_flash_ns','x_t0','y_t0','x_local','y_local','dca_source_mm','angle_calibrated','tanx','tany']
f=(ds.field('t_since_flash_ns')>=25e6)&ds.field('gated')&(ds.field('x_t0')<=300)&(ds.field('y_t0')<=300)
D=P.read(C,arms='AC',filter=f); D=D[~D.run.astype(str).isin(['run_79','run_81'])&D.angle_calibrated.astype(bool)]
cos=set(P.cosmic_tags()); D['tag']=D.run.astype(str)+'/'+D.subrun.astype(str)
D['n']=D.groupby(['tag','event_id','arm']).x_local.transform('size')
W='/media/ucla/work/ntof_pass2/g4lib2/b12_digi/'; s=open(os.path.dirname(os.path.abspath(__file__))+'/predict.py').read(); exec(s[s.index('def tr'):s.index('rows=[]')]); st=json.load(open(W+'strata.json')); T=sum(st.values()); E=[0,12,24,40,60,80,120,160,400]
for a in 'AC':
    d=D[D.arm==a]; N=d.groupby(['tag','event_id']).ngroups; q=d[d.n==2].sort_values(['tag','event_id','dca_source_mm']); g=q.groupby(['tag','event_id'],sort=False); A,B=g.nth(0),g.nth(1); M=len(A)
    print(f'== {a}: tracked events {N}, with two tracks {M} = {100*M/N:.3f} %, three or more {d[d.n>2].groupby(["tag","event_id"]).ngroups}')
    c1=(d.x_local//10*50+d.y_local//10); c2=(B.x_local//10*50+B.y_local//10); v=c2.value_counts(); r1=c1.value_counts(normalize=True)
    print('   second track (the one further from the capsule), 10 mm cells: used',len(v),' five fullest hold %.1f %%'%(100*v.head(5).sum()/M),' cells',[(int(k//50*10),int(k%50*10),int(x),round(float(r1.get(k,0)*M),1)) for k,x in v.head(5).items()],'(x, y, pairs, expected from all tracks)')
    p1=(d.dca_source_mm<40).mean(); print('   within 40 mm of the capsule axis: all tracks %.3f, nearer track %.3f, further track %.3f'%(p1,(A.dca_source_mm<40).mean(),(B.dca_source_mm<40).mean()))
    sep=np.maximum(abs(A.x_local.values-B.x_local.values),abs(A.y_local.values-B.y_local.values)); hd=np.histogram(sep,E)[0]/N*100
    R=pd.read_parquet(W+f'b12_{a}.parquet'); G=[[t for t in tr(c) if ok(*t)] for c in R.cand]; R['n']=list(map(len,G)); R['s']=[max(abs(t[0][0]['p0']-t[1][0]['p0']),abs(t[0][1]['p0']-t[1][1]['p0'])) if len(t)>=2 else np.nan for t in G]
    den=sum(st[k]/T*(R[R.file==k].n>=1).mean() for k in st); hs=sum(st[k]/T*np.histogram(R[R.file==k].s.dropna(),E)[0]/(R.file==k).sum() for k in ('pair','near'))/den*100
    B2=np.histogram(sep[(B.dca_source_mm<40).values],E)[0]/N*100
    print(pd.DataFrame(dict(sep=[f'{x}-{y}' for x,y in zip(E,E[1:])],data=hd,data_both_pointing=B2,sim_12B=hs,data_minus_sim=hd-hs)).round(4).to_string(index=False)); print('   sums data %.3f both pointing %.3f sim %.3f'%(hd.sum(),B2.sum(),hs.sum()))
