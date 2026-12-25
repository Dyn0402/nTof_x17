"""reduce_sim.py <sample dir under full_sim> <file regex> <tag> -- per (event, arm) prompt scintillator deposits (MeV) from Geant4 HitTrees on EOS.
Wall groups are the detector's own: 16 instrumented bars (chan 1-16 of 20, 25 mm each), 4 bars per group (edges -225,-125,-25,75,175 mm).
Kept: events with, in one arm, a wall group >= 0.1 MeV and a plastic bar >= 1.0 MeV; then every arm of these events with any deposit.
Hits: time < 1e8 ns, no neutron / gamma rows (as same_arm_pairs.py). ntrk = e+- tracks with >= 20 mm span in the drift gap.  -> sim/<tag>_<job>.parquet"""
import sys,os,re,time,numpy as np,pandas as pd,uproot,xf2 as xio
from XRootD import client
samp,rx,tag=sys.argv[1:4]; D='/eos/experiment/ntof/data/x17/full_sim/'+samp
st,l=client.FileSystem('root://eospublic.cern.ch').dirlist(D); fs=sorted(e.name for e in l if re.search(rx,e.name) and e.name.endswith('.root'))
for fn in fs:
    j=re.search(r'job(\d+)',fn)[1]; o=f'sim/{tag}_{j}.parquet'
    if os.path.exists(o): continue
    t0=time.time()
    try:
        x=xio.XF(f'root://eospublic.cern.ch/{D}/{fn}'); f=uproot.open(x); P=[];G=[]
        t=f['HitTree']; cols=['eventID','trackID','armID','detType','particle','u','w','edep','time']; ST=4_000_000
        for s0 in range(0,t.num_entries,ST):
            xio.pre(x,t,cols,s0,min(s0+ST,t.num_entries)); a=t.arrays(cols,library='np',entry_start=s0,entry_stop=min(s0+ST,t.num_entries))
            det=a['detType'].astype(str); p=a['particle'].astype(str); k=(a['time']<1e8)&(p!='neutron')&(p!='gamma'); s=k&np.isin(det,['PlasticScint','BackScintL','BackScintR','LiqScint_1'])
            u=a['u'][s]; d=det[s]; ch=np.where(d=='PlasticScint',np.clip((u+250)//25,0,19),np.where(d=='BackScintL',20,np.where(d=='BackScintR',21,22))).astype('i1')
            P.append(pd.DataFrame(dict(event=a['eventID'][s],arm=a['armID'][s].astype('i1'),chan=ch,e=a['edep'][s])).groupby(['event','arm','chan']).e.sum().reset_index())
            g=k&(det=='DriftGas')&np.isin(p,['e-','e+']); q=pd.DataFrame(dict(event=a['eventID'][g],arm=a['armID'][g].astype('i1'),track=a['trackID'][g],w=a['w'][g])); G.append(q.groupby(['event','arm','track']).w.agg(['min','max']).reset_index())
        d=pd.concat(P).groupby(['event','arm','chan']).e.sum().reset_index(); d['e']/=1e6
        d['c']=np.where(d.chan==22,'l',np.where(d.chan==20,'pL',np.where(d.chan==21,'pR',np.where((d.chan>=1)&(d.chan<=16),'g'+((d.chan-1)//4).astype(str),'wx')))); 
        m=d.groupby(['event','arm','c']).e.sum().unstack(fill_value=0).reindex(columns=['g0','g1','g2','g3','wx','pL','pR','l'],fill_value=0).reset_index()
        kp=m[(m[['g0','g1','g2','g3','wx']].max(axis=1)>=.1)&(m[['pL','pR']].max(axis=1)>=1.)].event.unique(); m=m[m.event.isin(kp)]
        g=pd.concat(G).groupby(['event','arm','track']).agg({'min':'min','max':'max'}).reset_index(); g=g[(g['max']-g['min']>=20)&g.event.isin(kp)]; m=m.merge(g.groupby(['event','arm']).size().rename('ntrk').reset_index(),how='left',on=['event','arm']).fillna({'ntrk':0})
        E=f['EventTree']; R=[]
        ec=['eventID','em_ke','capture_vol','neutron_E_eV','weight','al_primary_MeV']
        for s0 in range(0,E.num_entries,1_000_000):
            xio.pre(x,E,ec,s0,min(s0+1_000_000,E.num_entries)); a=E.arrays(ec,library='ak',entry_start=s0,entry_stop=s0+1_000_000)
            i=np.isin(np.asarray(a['eventID']),kp); b=a[i]; R.append(pd.DataFrame({c:(np.array(b[c].tolist(),dtype=object) if c=='capture_vol' else np.asarray(b[c])) for c in b.fields}))
        r=pd.concat(R).rename(columns={'eventID':'event'}); m=m.merge(r,on='event',how='left'); m['nsim']=E.num_entries; m['job']=int(j)
        for c in m.columns:
            if m[c].dtype==np.float64: m[c]=m[c].astype('f4')
        m.to_parquet(o,index=False); print(fn,len(kp),f'{time.time()-t0:.0f}s',flush=True)
    except Exception as e: print(fn,'ERR',repr(e)[:300],flush=True)
