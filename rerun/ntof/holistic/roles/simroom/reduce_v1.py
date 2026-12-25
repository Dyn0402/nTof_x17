"""reduce.py <root file> <out.parquet> -- compact Geant4 output (--compact) -> one row per (event, arm) with any wall or plastic deposit in events that hold a loose trigger.
g0-g3 wall groups (16 bars, 4 per group), pL/pR plastic bars, l liquid [MeV, unsmeared]; tw/tp mean deposit time of the largest group / bar [ns]; ntrk e+- crossing >= 20 mm of the gap; nok those with |tan| < 0.5 at the first step
(definition of pairs/s4_src.py); gas = energy in the gap [keV]; EventTree: neutron_E_eV, capture_vol, capture_proc, first_vol, cap_*; w_vol/w_proc = birth of the electron that made the wall signal."""
import sys,uproot,numpy as np,pandas as pd
src,out=sys.argv[1:3]; f=uproot.open(src); T=f['HitTree']; UH=np.array([[0,0,-1],[0,0,1],[1,0,0],[-1,0,0.]]); WH=np.array([[1,0,0],[-1,0,0],[0,0,1],[0,0,-1.]]); C=['eventID','trackID','parentID','armID','detType','particle','u','v','w','edep','time','px','py','pz','origin_vol','origin_proc','ke','ox','oy','oz']
P=[]
s_=lambda a:np.char.rstrip(a.astype(str),'\x00')
for t in T.iterate(C,library='np',step_size='200 MB') if T.num_entries else []:
    d=pd.DataFrame({c:(pd.Categorical(s_(t[c])) if t[c].dtype==object else t[c]) for c in C}); P.append(d[(d.time<1e8)&~d.particle.isin(['gamma','neutron'])].assign(detType=lambda x:x.detType.astype(str),origin_vol=lambda x:x.origin_vol.astype(str),origin_proc=lambda x:x.origin_proc.astype(str),particle=lambda x:x.particle.astype(str)))
if not P: print(src,'empty'); pd.DataFrame().to_parquet(out); sys.exit()
d=pd.concat(P,ignore_index=True); d['e']=d.edep/1e6; K=['eventID','armID']
w=d[d.detType=='PlasticScint'].copy(); w['b']=np.floor((w.u+250)/25).astype(int); w=w[(w.b>=1)&(w.b<=16)]; w['g']=(w.b-1)//4; w['et']=w.e*w.time
G=w.groupby(K+['g'])[['e','et']].sum().reset_index(); g=G.pivot(index=K,columns='g',values='e').reindex(columns=range(4)).fillna(0); g.columns=['g0','g1','g2','g3']; m=G.sort_values('e').drop_duplicates(K,keep='last').set_index(K); g['tw']=m.et/m.e
b=w.groupby(K+['trackID']).agg(e=('e','sum'),w_vol=('origin_vol','first'),w_proc=('origin_proc','first')).reset_index().sort_values('e').drop_duplicates(K,keep='last').set_index(K)[['w_vol','w_proc']]
q=d[d.detType.isin(['BackScintL','BackScintR'])].copy(); q['et']=q.e*q.time; Q=q.groupby(K+['detType'])[['e','et']].sum().reset_index(); p=Q.pivot(index=K,columns='detType',values='e').reindex(columns=['BackScintL','BackScintR']).fillna(0); p.columns=['pL','pR']; m=Q.sort_values('e').drop_duplicates(K,keep='last').set_index(K); p['tp']=m.et/m.e
l=d[d.detType=='LiqScint_1'].groupby(K).e.sum().rename('l')
D=d[d.detType=='DriftGas'].sort_values('time',kind='stable'); a=D.armID.to_numpy(); mom=D[['px','py','pz']].to_numpy(); pw=(mom*WH[a]).sum(1); D=D.assign(tu=(mom*UH[a]).sum(1)/pw,tv=mom[:,1]/pw)
L=D.groupby(K+['trackID']).agg(part=('particle','first'),parent=('parentID','first'),u0=('u','first'),v0=('v','first'),w0=('w','first'),lo=('w','min'),hi=('w','max'),tu=('tu','first'),tv=('tv','first'),ke=('ke','first'),e=('e','sum'),ov=('origin_vol','first'),op=('origin_proc','first')).reset_index()
L=L[L.part.isin(['e-','e+'])]; L['k20']=(L.hi-L.lo)>=20; L['ok']=L.k20&(L.tu.abs()<.5)&(L.tv.abs()<.5); L['um']=L.u0+L.tu*(35.1-L.w0); L['vm']=L.v0+L.tv*(35.1-L.w0)
gg=L.groupby(K).agg(ntrk=('k20','sum'),nok=('ok','sum')); gg['gas']=D.groupby(K).e.sum()*1e3
o=L[L.ok].sort_values('ke',ascending=False); sec=o[o.groupby(K).cumcount()==1].set_index(K)[['ov','op','ke','um','vm','parent']].add_prefix('s_'); fst=o.drop_duplicates(K).set_index(K)[['um','vm','ke']].add_prefix('f_')
R=pd.concat([g,p,l,gg],axis=1).fillna(dict(g0=0,g1=0,g2=0,g3=0,pL=0,pR=0,l=0,ntrk=0,nok=0,gas=0)).join(b).join(fst).join(sec).reset_index()
E=f['EventTree'].arrays([c for c in ['eventID','neutron_E_eV','capture_vol','capture_proc','first_vol','cap_x','cap_y','cap_z','cap_t','weight','al_primary_MeV'] if f['EventTree']['event_type'].array(library='np',entry_stop=1)[0]==2 or c not in('capture_vol','capture_proc','first_vol')],library='np'); E=pd.DataFrame({c:(s_(v) if v.dtype==object else v) for c,v in E.items()}); R=R.merge(E,on='eventID',how='left')
for c in R.columns:
    if R[c].dtype==np.float64: R[c]=R[c].astype('f4')
R.to_parquet(out,index=False); print(src,'events',R.eventID.nunique(),'rows',len(R))
