"""mktable.py -- recovery_table.csv (per strip) from recov2_ch.parquet and run_scale.csv from the campaign fits (camp/) or from recov_ch.parquet"""
import pandas as pd,numpy as np,glob
from donors import posmap,FE
C=pd.read_parquet('recov2_ch.parquet'); O=[]
VW={FE[a][i]:(a,'xy'[i]) for a in 'ACD' for i in (0,1)}; SC={}
for (f,c),g in C[C.live].groupby(['feu','cls']):
    M=g[g.F==.5].pivot(index='ch',columns='key',values='lnT'); r=M.sub(M.median(1),axis=0)[M.median(1)>np.log(1.8)]; s=r.median() if len(r)>=20 else None; SC[f,c]=s
for (f,c),s in SC.items():
    if s is None: SC[f,c]=SC[f,'ded']*1.2
for (f,c),g in C.groupby(['feu','cls']):
    a,p=VW[f]; pm=posmap(a)[p]; pos=199.29-pm if p=='x' else pm-199.29; q=pd.DataFrame(dict(ch=np.arange(512),arm=a,view=p,feu=f,cls=c,pos=pos)); s=SC[f,c]
    for n,F in (('lnT',.5),('lnT_lo',.25),('lnT_hi',.7)):
        M=g[(g.F==F)&g.live].pivot(index='ch',columns='key',values='lnT').sub(s,axis=1); q[n]=M.median(1).reindex(q.ch).to_numpy()
        if n=='lnT': q['sd']=(1.4826*M.sub(M.median(1),axis=0).abs().median(1)).reindex(q.ch).to_numpy()
    q['S']=g[(g.F==.5)&g.live].groupby('ch').S.median().reindex(q.ch).to_numpy(); q['live']=(g[g.F==.5].groupby('ch').live.mean().reindex(q.ch).to_numpy()>.5).astype(int); O.append(q)
Q=pd.concat(O).dropna(subset=['pos']); kk=['arm','view','feu','ch','pos']; T=Q[Q.cls=='ded'].drop(columns='cls').merge(Q[Q.cls=='par'].drop(columns='cls'),on=kk,suffixes=('_ded','_par')); T['live']=T[['live_ded','live_par']].min(axis=1)*(T[['lnT_ded','lnT_par','S_ded','S_par']].notna().all(axis=1)); T=T.drop(columns=['live_ded','live_par']).fillna(0); T.round(4).to_csv('recovery_table.csv',index=False)
print(T.groupby(['arm','view'])[['live','S_ded','S_par','sd_ded']].median(),T.groupby(['arm','view']).live.sum())
P=pd.read_parquet('recov_pulse.parquet'); P=P[~P.key.str.contains('run_161|run_76')&np.isfinite(P.err)]; sg=P.groupby(['feu','cls']).lng.std().clip(.02,.2); R=[]
fs=sorted([f for f in glob.glob('camp/ch_*.parquet') if '_99' not in f])
if fs:
    K=pd.concat(map(pd.read_parquet,fs)); K=K[K.live]
else: K=pd.read_parquet('recov_ch.parquet'); K=K[K.live&~K.key.str.contains('run_161|run_76')]
kk=set(C.key)
for (f,c),g in K.groupby(['feu','cls']):
    a,p=VW[f]; M=g.pivot(index='ch',columns='key',values='lnT'); ref=M[[k for k in M if k in kk]].median(1); w=ref>np.log(1.8)
    if w.sum()<20: continue
    s=M.sub(ref,axis=0)[w].median(); R+=[dict(arm=a,view=p,cls=c,key=k,run=int(k.split('_')[1]),lns=v) for k,v in s.items()]
R=pd.DataFrame(R); R.to_csv('acq_scale.csv',index=False); W=R.groupby(['arm','cls','key','run']).lns.mean().reset_index(); W=W.groupby(['arm','cls','run']).lns.agg(['mean','std','count']).reset_index()
B=W.copy(); within=W.groupby(['arm','cls'])['std'].median().fillna(.05); W['sd']=np.sqrt(W['std'].fillna(0)**2+[max(within.get((a,c),.05),.03)**2/n for a,c,n in zip(W.arm,W.cls,W['count'])]); W['sd_g']=[sg.get((FE[a][0],c),.05) for a,c in zip(W.arm,W.cls)]
W=W.rename(columns=dict(mean='lns',count='n_acq'))[['arm','cls','run','lns','sd','n_acq','sd_g']]
if not len(W[(W.arm=='C')&(W.cls=='par')]): X=W[(W.arm=='C')&(W.cls=='ded')].copy(); X['cls']='par'; X['lns']*=1.2; W=pd.concat([W,X])
W.round(4).to_csv('run_scale.csv',index=False); print(W.round(3).to_string())
