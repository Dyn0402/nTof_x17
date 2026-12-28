"""musel.py -- strata of the simulated muon events, chamber by chamber, and the events to digitise -> mu_truth.parquet, musel_{A,C}.parquet, musteps_{A,C}.parquet.  pair: >= 2 tracks >= 20 mm with |tan| < .5; near: other full track; lone"""
from lib2 import *; import glob; K=['event','arm']; NP,NN,NL=int(__import__('sys').argv[1]),400,250; T=[];X={'A':[],'C':[]}
fs=sorted(glob.glob(S+'mu/m_*_trk.parquet')); n0=0
for f in fs:
    j=int(f.split('m_')[-1][:4]); t=pd.read_parquet(f); t['ins']=t.full&(t.tu.abs()<.5)&(t.tv.abs()<.5); t['mu']=t.particle.str.startswith('mu'); g=t.groupby(K).agg(n=('full','sum'),k=('ins','sum'),mu=('mu','max'),own=('own','max')).reset_index(); g['kind']=np.select([g.k>=2,g.n>=2],['pair','near'],'lone'); g['xr']=0
    p=t[t.ins].copy(); p['um']=p.u+p.tu*(35.1-p.w); p['vm']=p.v+p.tv*(35.1-p.w); p=p.merge(g.loc[g.kind=='pair',K],on=K).sort_values(['mu','ke'],ascending=False); a=p.drop_duplicates(K); b=p[p.duplicated(K)].drop_duplicates(K); z=a.merge(b,on=K,suffixes=('1','2')); z['s']=np.maximum(abs(z.um1-z.um2),abs(z.vm1-z.vm2)); g=g.merge(z[K+['s','origin_vol2','ke1','ke2','um1','vm1','tu1','tv1','um2','vm2','tu2','tv2','mu1','mu2','ox2','oy2','oz2']],on=K,how='left'); g['file']=j; g['key']=j*10**8+g.event*4+g.arm; T.append(g)
T=pd.concat(T,ignore_index=True); T.to_parquet(S+'mu_truth.parquet')
for a in 'AC':
    t=T[T.arm==G4[a]]; print(a,len(t),t.kind.value_counts().to_dict(),'pair share %.4f'%(t.kind=='pair').mean(),'born',t.origin_vol2.value_counts().head(12).to_dict()); r=np.random.RandomState(3); s=pd.concat([t[t.kind==k].sample(min(n,(t.kind==k).sum()),random_state=r) for k,n in (('pair',NP),('near',NN),('lone',NL))]).sample(frac=1,random_state=r); s.to_parquet(S+f'musel_{a}.parquet'); O=[]
    for j,g in s.groupby('file'):
        x=pd.read_parquet(S+f'mu/m_{j:04d}_steps.parquet'); x['key']=j*10**8+x.event.astype('int64')*4+x.arm; O.append(x[x.key.isin(g.key)])
    x=pd.concat(O).sort_values(['key','trackID','time']); x=x[x.w>=35.1-{'A':27.7,'C':29.1}[a]]; x[['key','trackID','u','v','w','edep','time']].to_parquet(S+f'musteps_{a}.parquet',index=False); print('  steps',len(x),x.key.nunique(),'edep unit check, keV per lone track',(x.groupby('key').edep.sum()/1e3).median())
