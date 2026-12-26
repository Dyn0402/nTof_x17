"""select_b12.py <dir with *_{arms,tracks,xray,steps}.parquet> <out dir> [--edges old] -- step 1 after the Geant4 jobs: choose the tracked, triggered arms A and C to digitise.
Trigger = the final edges of role escale (scint_cal.triggers: per bar, with the measured resolution, fixed seed); --edges old = largest wall bar >= 0.285 MeV and largest plastic bar >= 3.2 MeV.  Tracked = an e+- crossing >= 20 mm of the gap with |tan| < 0.5 in both views at its entry.
The measured capsule pose makes the four arms different, therefore each chamber uses its own arm only (the drawn-pose sample used A and C as copies).
Strata, exclusive, in this order: pair (>= 2 such leptons), xray (an X-ray converted in the gap, >= 1 keV), near (another crossing lepton outside 0.5), lone.  All pairs, X-rays and near, 4000 lone per arm.
Beam place: files k* have their decay points at beam offset (10,4.5), files f* at (6,0), same capsule.  truth.parquet holds for every tracked triggered arm the weight to the places (10,4.5), (6,0), (12,6):
w = N P_place / sum over the two kinds of (decays x P_kind), beamweight.py."""
import glob,json,os,sys,numpy as np,pandas as pd
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import scint_cal as SC, beamweight as BW; PLACE={'10_4.5':(10.,4.5),'6_0':(6.,0.),'12_6':(12.,6.)}; GENP=lambda b:(6.,0.) if os.path.basename(b).startswith('f') else (10.,4.5); NG={}
I,O=sys.argv[1:3]; OLD='--edges' in sys.argv and sys.argv[sys.argv.index('--edges')+1]=='old'
def fired(a,j):
    if OLD: return a[(a.wall_max>=.285)&(a.plas_max>=3.2)]
    return pd.concat([d[SC.triggers(d[['pL','pR']].to_numpy(float),d[['g0','g1','g2','g3']].to_numpy(float),'DBAC'[i],np.random.default_rng([1226,j,i]))[0]] for i,d in a.groupby('arm')])
os.makedirs(O,exist_ok=True); K=['job','event','arm']; F=sorted(glob.glob(I+'/*_arms.parquet')); assert F and len(F)<1000; E=[]; X=[]; nd=0
for j,f in enumerate(F):
    b=f[:-13]; n1=int(open(b+'_skim.csv').read().split()[1].split(',')[0]); nd+=n1; NG[GENP(b)]=NG.get(GENP(b),0)+n1; a=pd.read_parquet(f); a=fired(a,j)[['event','arm']]
    t=pd.read_parquet(b+'_tracks.parquet',columns=['event','arm','tu','tv','full','ke']); t=t[t.full]; t['inside']=(t.tu.abs()<.5)&(t.tv.abs()<.5); g=t.groupby(['event','arm']).agg(n=('inside','size'),k=('inside','sum')).reset_index()
    e=a.merge(g,on=['event','arm']); e=e[e.k>=1].assign(job=j).merge(pd.read_parquet(b+'_events.parquet',columns=['event','x','y','z']),on='event'); x=pd.read_parquet(b+'_xray.parquet').assign(job=j); E.append(e); X.append(x)
e=pd.concat(E,ignore_index=True); x=pd.concat(X,ignore_index=True); m=pd.MultiIndex.from_frame(e[K]).isin(pd.MultiIndex.from_frame(x[K])); e['kind']=np.select([e.k>=2,m,e.n>=2],['pair','xray','near'],'lone')
dens=lambda p:BW.P(e.x-BW.CAP[0]-p[0],e.z-BW.CAP[1]-p[1]); q=sum(n*dens(p) for p,n in NG.items())/nd; assert (q>0).all() or (q<=0).mean()<1e-3,(q<=0).mean(); print('decays per beam place of the points',NG,'points without density',int((q<=0).sum()))
for k,p in PLACE.items(): e['w_'+k]=np.where(q>0,dens(p)/np.where(q>0,q,1),0.)
e['eventID']=(e.job*10**6+e.event)*4+e.arm; e.drop(columns=['n','k']).to_parquet(O+'/truth.parquet',index=False); st={}
for i,a in enumerate('DBAC'):
    s=e[e.arm==i].kind.value_counts().reindex(['pair','xray','near','lone'],fill_value=0); st[a]={k:int(v) for k,v in s.items()}; n=s.sum(); print(a,'tracked triggered',n,st[a],'true second track %.3f +- %.3f %%'%(100*s.pair/n,100*s.pair**.5/n))
json.dump(dict(decays=nd,**st),open(O+'/strata.json','w')); print('decays',nd)
lim=dict(lone=4000); sel=pd.concat([d.sample(min(len(d),lim.get(k,10**9)),random_state=1224) for (a,k),d in e[e.arm>=2].groupby(['arm','kind'])]); S=[]
for j,f in enumerate(F):
    z=sel[sel.job==j]; s=pd.read_parquet(f[:-13]+'_steps.parquet'); s=s.merge(z[['event','arm','kind']],on=['event','arm']); s=s[s.time<1e5]; S.append(s.rename(columns=dict(event='eventID',arm='armID')).assign(file='b12_job%03d'%j))
S=pd.concat(S,ignore_index=True); got=S.groupby(['file','eventID','armID']).ngroups; print('selected',len(sel),'with steps',got,'rows',len(S)); assert got==len(sel); S.to_parquet(O+'/steps.parquet',index=False)
