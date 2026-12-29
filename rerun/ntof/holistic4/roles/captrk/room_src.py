"""room_src.py -- 3He room runs without the sheet (nplate, nph_*): own-arm triggers (escale's edges) with and without a track (>= 20 mm, |tan| < 0.5) per nominal pulse, by time and by the place of the capture -> room_clu.parquet, room_src.csv"""
import sys,os,gzip,numpy as np,pandas as pd; R='/media/ucla/work/ntof_pass2/holistic3/room/'; H=os.getcwd()+'/'; os.chdir(R); sys.path[:0]=[R,'/home/dylan/PycharmProjects/nTof_x17/ntof_calorimetry']; import ana,scint_cal as SC
J={t:j for t,j in ana.jobs(['condor/nplate.sub']).items() if t.startswith('nph_')}; n={}
for j in J.values(): n[j['lo']]=n.get(j['lo'],0)+j['n']
F=[]
V=pd.concat([pd.read_csv(f'eos/nplate/{t}_tally.csv.gz',usecols=['vol','name','tag','mat'],keep_default_na=False).drop_duplicates('vol') for t in list(J)[:6]+[t for t in J if '_e5_' in t][:6]]).drop_duplicates('vol'); 
rng=np.random.default_rng(4)
for t,j in J.items():
    a=ana.uproot.open(f'eos/nplate/{t}_clu.root')['clu'].arrays(['ev','arm','t','g','p','kind','Z','vol','x','y','z','ntr','dca','ytr','tu','tv','ke','u','v'],library='np'); d=pd.DataFrame({k:v for k,v in a.items() if v.ndim==1}); G,P=a['g'],a['p']; d['w']=ana.npulse(j['lo'],j['hi'])/n[j['lo']]; d['trig']=0.
    for i in range(8):
        for k,A in enumerate('DBAC'):
            m=(d.arm==k).to_numpy(); d.loc[m,'trig']+=SC.triggers(P[m],G[m],A,rng)[0]/8
    d['gm'],d['pm']=G.max(1),P.max(1); d['job']=t; F.append(d)
d=pd.concat(F,ignore_index=True).merge(V,on='vol',how='left'); d['ms']=d.t/1e6; d=d[d.kind!=3]; d.to_parquet(H+'room_clu.parquet'); d['wt']=d.w*d.trig; d['src']=np.where(d.name.fillna('').str.startswith('He3Cap'),d.name,d.tag.fillna('?')); d.loc[d.src=='setup','src']='setup '+d.name.fillna('')
E=[1.05,4,8,12,16,20,25,40]; d=d[(d.ms>E[0])&(d.ms<E[-1])]; d['b']=np.digitize(d.ms,E)-1; d['trk']=d.ntr>0
g=d.groupby('b').apply(lambda q:pd.Series(dict(trig=q.wt.sum(),e=(q.wt**2).sum()**.5,trk=(q.wt*q.trk).sum(),ek=((q.wt*q.trk)**2).sum()**.5,two=(q.wt*(q.ntr>1)).sum(),n=(q.trig*q.trk).sum(),nAC=(q.trig*q.trk*(q.arm>1)).sum())),include_groups=False); g['f']=g.trk/g.trig; g.index=[f'{E[i]}-{E[i+1]}' for i in g.index]; print(g.round(3).to_string())
for nm,q in (('1-8 ms',d[d.ms<8]),('8-25 ms',d[(d.ms>8)&(d.ms<25)])):
    s=q.groupby('src').apply(lambda q:pd.Series(dict(trig=q.wt.sum(),e=(q.wt**2).sum()**.5,trk=(q.wt*q.trk).sum(),ek=((q.wt*q.trk)**2).sum()**.5,pt=(q.wt*(q.trk&(q.dca<40))).sum())),include_groups=False).sort_values('trk',ascending=False); print(nm,'total',(s.trig.sum()).round(2),s.trk.sum().round(2)); print(s.head(22).round(3).to_string())
