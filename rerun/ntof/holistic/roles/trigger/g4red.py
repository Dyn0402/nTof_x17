"""g4red.py lib|b12 FIRST LAST -- per (event, arm) scintillator sums and gas activity from the Geant4 ROOT files on EOS, for every event with >= 0.12 MeV in a wall group and >= 1 MeV in a plastic bar
of one arm (no request on the gas). -> g4/<set>_NNN.parquet (triggered-ish events, all arms with any deposit) and .json (events simulated)
arm: 0-3 = A B C D. g0-g3 wall-group MeV, pL pR plastic MeV, ls liquid MeV, gas keV; nlep20 = charged leptons crossing >= 20 mm of drift, nlepok = the same with |tan| < 0.5 in both views;
gmin span; src_* = origin process / volume of the track that gives most of the fired wall group, wall_in_gas = share of that group's energy given by tracks that also crossed the gas of the same arm"""
import sys,os,json,time,xio,uproot,numpy as np,pandas as pd
S,a0,a1=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); base='root://eospublic.cern.ch//eos/experiment/ntof/data/x17/full_sim/'
P={'lib':base+'neutrons_thermal_ear2_g3163d6b/neutron_bg_job%03d_t0.root','b12':base+'b12_cfrp_ear2_g3163d6b_m2/b12_job%03d_t0.root'}[S]; AM=np.array([3,1,0,2])
B=['eventID','trackID','armID','detType','particle','u','v','w','edep','time','origin_proc','origin_vol','origin_ke']; NMAX=10**9 if S=='lib' else 5_000_000
for n in range(a0,a1):
    o=f'g4/{S}_{n:03d}'; t0=time.time()
    if os.path.exists(o+'.json'): continue
    x=xio.XF(P%n); f=uproot.open(x); t=f['HitTree']; N=min(t.num_entries,NMAX); Q=[]; step=3_000_000
    for e in range(0,N,step):
        z=min(e+step,N); x.c=[]; x.prefetch(t,B[:],e,z)
        d=pd.DataFrame(t.arrays(['eventID','trackID','armID','u','v','w','edep','time'],library='np',entry_start=e,entry_stop=z))
        for c in ('detType','particle','origin_proc','origin_vol'): d[c]=pd.Categorical(t[c].array(library='np',entry_start=e,entry_stop=z))
        d['oke']=t['origin_ke'].array(library='np',entry_start=e,entry_stop=z); d=d[(d.time<1e8)|(S=='b12')]; k=d.particle.isin(['e-','e+','proton','alpha','triton','mu-','mu+','deuteron','Al28','gamma','neutron'])
        d=d[~d.particle.isin(['gamma','neutron'])]; 
        for c in ('detType','particle','origin_proc','origin_vol'): d[c]=d[c].astype(str)
        Q.append(d)
    d=pd.concat(Q,ignore_index=True); last=d.eventID.max(); 
    if N<t.num_entries: d=d[d.eventID<last]
    nsim=int(last) if N<t.num_entries else f['EventTree'].num_entries; d['arm']=AM[d.armID.to_numpy()]; d['e']=d.edep/1e6; print(d.detType.value_counts().to_dict())
    w=d[d.detType=='PlasticScint'].copy(); w['b']=np.clip((w.u+250)//25,0,19).astype(int); w=w[(w.b>=1)&(w.b<=16)]; w['g']=(w.b-1)//4; W=w.groupby(['eventID','arm','g']).e.sum().unstack(fill_value=0).reindex(columns=range(4),fill_value=0); W.columns=[f'g{i}' for i in range(4)]
    q=d[d.detType.isin(['BackScintL','BackScintR'])].groupby(['eventID','arm','detType']).e.sum().unstack(fill_value=0).reindex(columns=['BackScintL','BackScintR'],fill_value=0); q.columns=['pL','pR']
    ls=d[~d.detType.isin(['PlasticScint','BackScintL','BackScintR','DriftGas'])].groupby(['eventID','arm']).e.sum().rename('ls'); G=d[d.detType=='DriftGas']
    L=G.sort_values('time',kind='stable').groupby(['eventID','arm','trackID']).agg(u0=('u','first'),v0=('v','first'),w0=('w','first'),u1=('u','last'),v1=('v','last'),w1=('w','last'),e=('e','sum'),p=('particle','first'),lo=('w','min'),hi=('w','max')).reset_index()
    L['span']=L.hi-L.lo; dw=(L.w1-L.w0).where(lambda s:s.abs()>1e-3,1e-3); L['ok20']=(L.span>=20)&L.p.isin(['e-','e+']); L['ok']=L.ok20&((L.u1-L.u0).abs()<.5*dw.abs())&((L.v1-L.v0).abs()<.5*dw.abs())
    g=L.groupby(['eventID','arm']).agg(gas=('e','sum'),nlep20=('ok20','sum'),nlepok=('ok','sum'),span=('span','max')); g['gas']*=1e3
    T=W.join(q,how='outer').join(ls,how='outer').join(g,how='outer').fillna(0); fired=(T[['g0','g1','g2','g3']].max(axis=1)>=.12)&(T[['pL','pR']].max(axis=1)>=1.); ev=T.index.get_level_values(0)[fired].unique(); T=T[T.index.get_level_values(0).isin(ev)].copy(); T['fg']=T[['g0','g1','g2','g3']].to_numpy().argmax(1)
    w=w[w.eventID.isin(ev)]; r=w.groupby(['eventID','arm','g','trackID']).agg(e=('e','sum'),part=('particle','first'),proc=('origin_proc','first'),vol=('origin_vol','first'),oke=('oke','first')).reset_index(); ing=L[['eventID','arm','trackID','span']]; r=r.merge(ing,on=['eventID','arm','trackID'],how='left'); r=r.merge(T.reset_index()[['eventID','arm','fg']],left_on=['eventID','arm','g'],right_on=['eventID','arm','fg']); r['ein']=r.e.where(r.span.notna(),0)
    m=r.sort_values('e',ascending=False).groupby(['eventID','arm']).agg(src_part=('part','first'),src_proc=('proc','first'),src_vol=('vol','first'),src_ke=('oke','first'),et=('e','sum'),ein=('ein','sum')); m['wall_in_gas']=m.ein/m.et
    # origin of the main plastic deposit
    b=d[d.detType.isin(['BackScintL','BackScintR'])&d.eventID.isin(ev)].groupby(['eventID','arm','trackID']).agg(e=('e','sum'),proc=('origin_proc','first'),vol=('origin_vol','first')).reset_index().sort_values('e',ascending=False).groupby(['eventID','arm']).agg(pl_proc=('proc','first'),pl_vol=('vol','first'))
    T=T.join(m.drop(columns=['et','ein'])).join(b).reset_index()
    if S=='lib':
        E=f['EventTree']; x.c=[]; x.prefetch(E,['neutron_E_eV','capture_vol','capture_proc','cap_x','cap_y','cap_z'],0,E.num_entries); K=T.eventID.to_numpy()
        for c in ('neutron_E_eV','capture_vol','capture_proc','cap_x','cap_y','cap_z'): v=E[c].array(library='np'); T[c]=v[K] if c[0]!='c' or c[3]=='_' else v[K].astype(str)
    # energy-weighted times of the fired wall group and plastic bar
    y=w.assign(et=w.e*w.time).groupby(['eventID','arm','g'])[['e','et']].sum().reset_index().sort_values('e').drop_duplicates(['eventID','arm'],keep='last'); y['tw']=y.et/y.e
    z=d[d.detType.isin(['BackScintL','BackScintR'])&d.eventID.isin(ev)]; z=z.assign(et=z.e*z.time).groupby(['eventID','arm','detType'])[['e','et']].sum().reset_index().sort_values('e').drop_duplicates(['eventID','arm'],keep='last'); z['tp']=z.et/z.e
    T=T.merge(y[['eventID','arm','tw']],on=['eventID','arm'],how='left').merge(z[['eventID','arm','tp']],on=['eventID','arm'],how='left')
    T['file']=n; T.to_parquet(o+'.parquet',index=False); json.dump(dict(nsim=nsim,hits=int(N)),open(o+'.json','w')); print(n,nsim,len(ev),f'{time.time()-t0:.0f}s {x.got/1e6:.0f}MB',flush=True)
