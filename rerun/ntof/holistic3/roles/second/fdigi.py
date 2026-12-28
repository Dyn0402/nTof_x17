"""fdigi.py A|C n first -- S9: simulated 12B events with ONE electron (lone_p) digitised on overlay triggers that hold at least one unpaired noise candidate (overlay_{arm}.csv: ncand >= 1, no good track) -> fdig_{arm}_{first}.parquet.  Which false second tracks do an electron and leftover noise make together?"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/geant'); from dgc3 import *; import pickle,time
S2='/media/ucla/work/ntof_pass2/holistic3/second/'; D='/media/ucla/work/ntof_pass2/holistic/digi/'; arm,n,first=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
s=pd.read_parquet(D+f'sel_{arm}.parquet'); s=s[s.kind=='lone_p'].iloc[first:first+n]; x=pd.read_parquet(D+f'steps_{arm}.parquet'); x=x[x.key.isin(s.key)].reset_index(drop=True); k=x.key.to_numpy(); assert (np.diff(k)>=0).all()
Z=pickle.load(open(O+f'overlay_{arm}.pkl','rb')); c=pd.read_csv(D+f'overlay_{arm}.csv'); c=c[c.ngood==0]; good=set(c[c.ncand>=1].eid); ev=[o for o in Z['events'] if int(o['eid']) in good]; print(arm,'overlays',len(Z['events']),'with a candidate',len(ev),flush=True); pin,res,v=pins(arm); install(arm); init(SIMB[arm],Z['state'],arm); R=[]; t=time.time()
for q in s.itertuples():
    rng=np.random.default_rng([{'A':1,'C':2}[arm],1227,int(q.key)]); o=ev[rng.integers(len(ev))]; i,j=np.searchsorted(k,[q.key,q.key+1])
    if i==j: continue
    R.append(DG.run_one(dict(eid=int(o['eid']),steps=x.iloc[i:j][['u','v','w','edep','time']].reset_index(drop=True),ov=o,t0=pin[int(o['ftst_x'])]+float(rng.choice(res)),adc_per_e=ADC[arm],xy_split=1/(1+YX[arm]),v_true=v,seed=int(rng.integers(1<<31)),truth=dict(kind=q.kind,key=int(q.key),ov=int(o['eid'])))))
r=pd.DataFrame(R); r['error']=r.get('error'); r[['kind','key','ov','cand','error']].to_parquet(S2+f'fdig_{arm}_{first}.parquet'); print(arm,len(r),'errors',r.error.notna().sum(),'%.0f s'%(time.time()-t))
