"""reduce.py <root> : per (event, arm) table of track-like leptons and bar sums, for my local Geant4 runs."""
import sys, numpy as np, pandas as pd, uproot
# Chunk by chunk (an event split between two chunks is counted in the first and dropped from the second; < 1e-3 of events)
fp=sys.argv[1]; BR=["eventID","trackID","parentID","armID","detType","particle","u","v","w","edep","ke","px","py","pz","time","origin_proc"]
AX={0:((0,0,-1),(1,0,0)),1:((0,0,1),(-1,0,0)),2:((1,0,0),(0,0,1)),3:((-1,0,0),(0,0,-1))}
f=uproot.open(fp); ev=f['EventTree'].arrays(['eventID','inv_mass'],library='pd'); LL=[]; CC=[]; last=-1; hi=0; et=ev.set_index('eventID').inv_mass
def table(g,s):
    G=pd.concat(g).sort_values(['eventID','armID','trackID','time'],kind='stable'); S=pd.concat(s); key=['eventID','armID','trackID']
    q=G.groupby(key); L=q.first().join(q.w.agg(w_min='min',w_max='max')).reset_index(); L=L[(L.w_max-L.w_min)>=20].copy()
    if len(L):
        W=np.array([AX[a][1] for a in L.armID]); U=np.array([AX[a][0] for a in L.armID]); p=L[['px','py','pz']].to_numpy(); dw=(p*W).sum(1); L['tu'],L['tv'],L['dw']=(p*U).sum(1)/dw,p[:,1]/dw,dw
    B=S.groupby(['eventID','armID','ch']).edep.sum().reset_index(); B['p']=B.ch>=20
    wall=B[~B.p].groupby(['eventID','armID']).edep.max().rename('wall'); pl=B[B.p].groupby(['eventID','armID']).edep.max().rename('plas'); C=pd.concat([wall,pl],axis=1).fillna(0)/1e6
    return L.join(C[['wall','plas']],on=['eventID','armID']).fillna({'wall':0,'plas':0}),C.reset_index()
for t in f['HitTree'].iterate(BR,library='np',step_size='60 MB'):
    e=t['eventID']; new=e>last; last=max(last,int(e.max())); hi=last
    det=t['detType'].astype(str); prt=t['particle'].astype(str); pr=(t['time']<1e8)&new
    k=pr&(det=='DriftGas')&((prt=='e-')|(prt=='e+')); d=pd.DataFrame({x:t[x][k] for x in ("eventID","armID","trackID","parentID","u","v","w","ke","px","py","pz","time")}); d['op']=t['origin_proc'][k].astype(str); d['prt']=prt[k]
    k=pr&np.isin(det,['PlasticScint','BackScintL','BackScintR'])&(prt!='neutron')&(prt!='gamma'); c=pd.DataFrame({x:t[x][k] for x in ("eventID","armID","u","edep")}); c['ch']=np.where(det[k]=='PlasticScint',np.clip((c.u+250)//25,0,19),np.where(det[k]=='BackScintL',20,21))
    l,c=table([d],[c]); LL.append(l); CC.append(c)
L=pd.concat(LL); C=pd.concat(CC); L['E']=et.reindex(L.eventID).to_numpy(); C['E']=et.reindex(C.eventID).to_numpy(); n=hi+1 if '--partial' in sys.argv else len(ev)
st=fp.replace('_t0.root',''); L.to_parquet(st+'_lep.parquet'); C.to_parquet(st+'_scint.parquet'); open(st+'.n','w').write(str(n)); print(fp,n,len(L),len(C))
