from lib import *; from sim_pred import W,st,T
X=pd.read_parquet('cache/sim_tracks.parquet'); S=pd.read_parquet(W+'steps.parquet',columns=['eventID','trackID','armID','u','v','w','edep','file','ke','kind']); S['eventID']=(S.file.str[-3:].astype(int)*10**6+S.eventID.to_numpy())*4+S.armID; S=S[S.w>7.4]
g=S.sort_values('w').groupby(['kind','eventID','trackID']).agg(u=('u','last'),v=('v','last'),w0=('w','min'),w1=('w','max'),ke=('ke','max'),e=('edep','sum'),u0=('u','first'),v0=('v','first')).reset_index(); g=g[g.w1-g.w0>=20].sort_values(['eventID','ke'],ascending=[True,False])
print('leptons >=20mm per event',g.groupby(['kind','eventID']).size().groupby('kind').value_counts().unstack(0)); print('all tracks with steps',S.groupby(['kind','eventID']).trackID.nunique().groupby('kind').describe().round(2))
for k in ('pair','near','lone'): 
    N={'lone':4000,'pair':2123,'near':1500}[k]; print(k,{a:round(X[(X.arm==a)&(X.file==k)&(X.dist<10)].eventID.nunique()/N,3) for a in 'AC'})
h=g[g.kind=='pair'].groupby('eventID'); a,b=h.nth(0).set_index('eventID'),h.nth(1).set_index('eventID'); a=a.loc[b.index]; sep=np.maximum(abs(a.u-b.u),abs(a.v-b.v))
D=pd.DataFrame(dict(sep=sep,ke2=b.ke,ke1=a.ke,t1=a.index.map(dict(zip(a.index,g[g.kind=='pair'].groupby('eventID').trackID.nth(0)))) if 0 else 0))
for c in 'AC':
    x=X[(X.arm==c)&(X.dist<10)]; f=x.groupby(['eventID','match']).size(); D['f1'+c]=[(e,t) in f.index for e,t in zip(a.index,a.trackID)]; D['f2'+c]=[(e,t) in f.index for e,t in zip(b.index,b.trackID)]; D['n'+c]=D.index.map(x.groupby('eventID').size()).fillna(0)
    D['both'+c]=D['f1'+c]&D['f2'+c]; D['any'+c]=D['n'+c]>=1
cb=pd.cut(D.sep,[0,6,12,24,40,60,80,120,160,420]); print(D.groupby(cb,observed=True).agg(n=('sep','size'),f1A=('f1A','mean'),f2A=('f2A','mean'),bothA=('bothA','mean'),anyA=('anyA','mean'),f1C=('f1C','mean'),bothC=('bothC','mean'),ke2=('ke2','median')).round(2).to_string()); D.to_parquet('cache/sim_pairs_truth.parquet')
