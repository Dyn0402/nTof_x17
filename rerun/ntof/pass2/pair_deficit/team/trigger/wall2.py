"""Pairs without tracking: in events with >=1 track in the arm (own trigger), second wall group >= thr and wall energy tail. Data vs Geant4. Accidental second group from the off window."""
import pandas as pd,numpy as np,glob,json
C=dict(A=92.77,C=129.62,D=124.64); TH=.6*.4751; SA=dict(A=2,C=3,D=0); WT={'A':.28,'C':.293,'D':.297}; RW={'A':.12,'C':.16,'D':.18}
def stats(G,on=None):
    s=np.sort(G,1); i=G.argmax(1); H=G>=TH; far=np.zeros(len(G),bool)
    for a in range(4):
        for b in range(a+2,4): far|=H[:,a]&H[:,b]
    return dict(N=len(G),two=(H.sum(1)>=2).mean(),far=far.mean(),gt2=(s[:,3]>1.6*.4751).mean(),gt3=(s[:,3]>2.4*.4751).mean(),tot2=(G.sum(1)>1.6*.4751).mean(),med=np.median(s[:,3]))
rows=[];cols=['run','subrun','event_id','arm','t_since_flash_ns','x_t0','y_t0','hw_A','hw_C','hw_D']+[f'w{i}_amp_{o}' for i in range(1,9) for o in('on','off')]
D=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/scint_stack/tracks/stack_run_*.parquet')):
    t=pd.read_parquet(f,columns=cols); t=t[(t.t_since_flash_ns>=25e6)&(t.x_t0<=300)&(t.y_t0<=300)&t.arm.isin(list('ACD'))]
    t=t.drop_duplicates(['subrun','event_id','arm']); D.append(t)
D=pd.concat(D)
def grp(t,o): return np.stack([np.where(t[f'w{2*g+1}_amp_{o}'].notna()&t[f'w{2*g+2}_amp_{o}'].notna(),t[f'w{2*g+1}_amp_{o}'].fillna(0)+t[f'w{2*g+2}_amp_{o}'].fillna(0),0) for g in range(4)],1)
for a in 'ACD':
    t=D[(D.arm==a)&D[f'hw_{a}']]; rows.append(dict(s='data',arm=a,**stats(grp(t,'on')/C[a]))); off=grp(t,'off')/C[a]; rows.append(dict(s='data off-window any group',arm=a,N=len(t),two=(off>=TH).any(1).mean()))
A=pd.read_parquet('g4_arms.parquet'); L=pd.read_parquet('lep20.parquet'); L=L[(L.tu.abs()<.5)&(L.tv.abs()<.5)&L.fn.isin(A.fn.unique())]; T=L.groupby(['fn','event','arm']).agg(n=('arm','size')).reset_index()
A=A.merge(T,on=['fn','event','arm']); rng=np.random.default_rng(0)
for a in ('A','C','D','all'):
  for lab,q in (('G4',A.n>=1),('G4 one lepton',A.n==1),('G4 pair',A.n>=2)):
    x=A[q&(A.arm.isin([0,1,2,3]) if a=='all' else A.arm==SA[a])]; r=RW.get(a,.15); G=x[['g0','g1','g2','g3']].to_numpy(); G=np.clip(G+rng.normal(size=G.shape)*r*np.sqrt(G*.4751),0,None); ok=(G.max(1)>=.29)&(x.pm>=.72*3.35).to_numpy(); rows.append(dict(s=lab,arm=a,**stats(G[ok])))
R=pd.DataFrame(rows); print(R.round(4).to_string()); R.to_csv('wall2.csv',index=False)
