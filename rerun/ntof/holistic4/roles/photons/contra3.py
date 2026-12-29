"""contra3.py -- captures from the capsule in the data, changed step by step from holistic2 (ephys) to round 4 (ref4b, captrk). Same table of tracks (stage3_r4) up to the last two steps. Tracks per pulse of 7e12 p. -> contra_steps.csv"""
import os,sys; H=os.getcwd(); D2='/media/ucla/work/ntof_pass2/holistic2/ephys'; sys.path[:0]=[D2,'/home/dylan/PycharmProjects/nTof_x17/ntof_calorimetry']; os.chdir(D2); src=open('dca.py').read().split("eb=lambda")[0].replace("'x_local','p0_y'","'x_local','tanx','p0_y','tag','event_id','q_total'").replace("d=d[d.s!=0]","d['s1']=1."); exec(src); import pandas as pd, numpy as np
eb=lambda lo,hi:np.exp(-lo/T)-np.exp(-hi/T); EF=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/r5/cal/early_efficiency.csv'); os.chdir(H); d['base']=0.; m=d.s!=0; d.loc[m,'base']=(d.w/d.s)[m]
# unsigned weight for every track (bin and class), and acc -> early efficiency
u=d[m].assign(i=i[d.index.get_indexer(d.index)][m.to_numpy()] if len(i)==len(d) else np.digitize(d.ms[m],E)-1); mp=u.groupby(['arm','cls','i']).base.median(); k=pd.MultiIndex.from_arrays([d.arm,d.cls,np.digitize(d.ms,E)-1]); d['base']=mp.reindex(k).to_numpy()
ac=np.zeros(len(d)); ef=np.ones(len(d))
for a in 'AC':
    for c in('ded','par'):
        q=((d.arm==a)&(d.cls==c)).to_numpy(); ac[q]=acc(d.ms[q].to_numpy(),[a]*q.sum(),[c]*q.sum()); e=EF[(EF.arm==a)&(EF.cls==c)]; t=d.ms[q].to_numpy(); ef[q]=np.where(t<20,e.eff.to_numpy()[np.clip(np.searchsorted(e.lo.to_numpy(),t,'right')-1,0,len(e)-1)],1.)
R=[]
for a in 'AC':
    q=d[d.arm==a].copy(); s=(d.arm==a).to_numpy(); r=(ac/ef)[s]; px=q.x_local-239.6*q.tanx; q['px']=(px-np.median(px[(q.ms>40)&(q.dca_source_mm<30)])).abs(); top=~q.sort_values('q_total',ascending=False,kind='stable').duplicated(['tag','event_id']).reindex(q.index)
    W={'arrival-time weights':(q.s*q.base).to_numpy(),'early efficiency':(q.s*q.base).to_numpy()*r,'all arrival times, one track per trigger':q.base.to_numpy()*r*top.to_numpy()}
    for lo,hi in((5,8),(8,12)):
        def run(w,x,sig,side,kk,lin=None):
            v=q.assign(w=w); w=wt(v,a,lo); wL=wt(v,a,40); z=(q.ms>=lo)&(q.ms<hi); L=q.ms>=35; f=eb(lo,hi)/eb(35,74); S=lambda c:w[(z&c).to_numpy()].sum()-f*wL[(L&c).to_numpy()].sum(); n=S(q[x]<sig); fl=kk*S(q[x].between(*side)); b12=f*wL[(L&(q[x]<sig)).to_numpy()].sum(); return n-fl,b12,fl
        o=dict(arm=a,lo=lo,hi=hi); A,B12,F1=run(W['arrival-time weights'],'dca_source_mm',30,(40,90),.6); o.update({'1 dca<30 mm, flat level 40-90':A,'12B in the cut':B12,'level':F1}); o['2 |px|<40 mm, side 60-120']=run(W['arrival-time weights'],'px',40,(60,120),40/60)[0]; o['3 + early efficiency']=run(W['early efficiency'],'px',40,(60,120),40/60)[0]; o['4 + all arrival times']=run(W['all arrival times, one track per trigger'],'px',40,(60,120),40/60)[0]; R.append(o)
R=pd.DataFrame(R); fin=pd.read_csv(D2+'/ratio_final.csv'); R.insert(3,'0 published',[fin[(fin.arm==r.arm)&(fin.lo==r.lo)&(fin.how=='acc only')].net.iloc[0] for r in R.itertuples()]); 
P=pd.read_csv('../captrk/peak.csv'); R['6 captrk template']=[P[(P.arm==r.arm)&(P.cls==('par' if r.lo<8 else 'both'))&(P.lo>=r.lo)&(P.hi<=r.hi)].caps.sum() for r in R.itertuples()]; R['captrk prediction']=[P[(P.arm==r.arm)&(P.cls=='both')&(P.lo>=r.lo)&(P.hi<=r.hi)].pred.sum()*1.16 for r in R.itertuples()]
R.to_csv('contra_steps.csv',index=False); print(R.round(3).T.to_string())
