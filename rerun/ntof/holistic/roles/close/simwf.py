"""simwf.py -- the same digitised 12B events as digi/digi.py (same seeds), waveforms of 10+10 random found pairs with s<80 -> wf_digi.npz, sel_digi.parquet; also pair_digi.parquet (all found pairs, same columns as pairs.py, weight wt)"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/digi'); A=sys.argv[1:]; sys.argv=['x','A','1']
from dgc import *; import pickle; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/digi'); from bench_ana import tb_of; Q='/media/ucla/work/ntof_pass2/holistic/close/'; sys.path.insert(0,Q)
import importlib.util; sp=importlib.util.spec_from_file_location('cp',Q+'pairs.py'); CP=importlib.util.module_from_spec(sp); sp.loader.exec_module(CP)
import glob
FR=pd.read_csv(O+'sim_fraction.csv'); FR=FR[FR['count'].str.startswith('FROZEN')].set_index('arm').frac
T=[];CC=[]
for a in 'AC':
    E=pd.read_parquet(O+f'sim_events_{a}.parquet'); L=pd.read_parquet(O+f'sim_legs_{a}.parquet'); L=L[L.real&L.key.isin(E[E.nr>=2].key)]; N=pd.read_parquet(O+f'truth_{a}.parquet').kind.value_counts(); w=E.set_index('key').kind.map(N/E.kind.value_counts())
    k={x:i for i,x in enumerate(L.key.unique())}; R=[]
    for q in L.itertuples():
        for p,z in (('x',json.loads(q.cx)),('y',json.loads(q.cy))): R.append({**{f:np.nan for f in ('split_replaced','slope_reliable','n_candidates')},**z,'plane':p,'event_id':k[q.key],'track_id':q.trk})
    c=pd.DataFrame(R); t=tb_of(c,a); c['arm']=a; c['tag']='digi'; ev=pd.DataFrame(dict(key=L.key,event_id=L.key.map(k),track_id=L.trk,arm=a,tag='digi',run='digi',subrun='',ms=50.,x_local=L.x0,y_local=L.y0,tanx=L.tx,tany=L.ty,q_total=L.q)).merge(t[['event_id','track_id','tb']],on=['event_id','track_id'])
    r=CP.table(ev,c); ik={i:x for x,i in k.items()}; r['key']=r.event_id.map(ik); r['wt']=r.key.map(w); r['kind']=r.key.map(E.set_index('key').kind); r['ne']=r.key.map(E.set_index('key')['ne']); r['wt']*=FR[a]*1e3/r.wt.sum(); T.append(r); print(a,len(r))
T=pd.concat(T,ignore_index=True); T.to_parquet(Q+'pair_digi.parquet')
if A: sys.exit()
WW=[];NN=[];S=[]
for a in 'AC':
    q=T[(T.arm==a)&(T.s<80)].sample(10,random_state=11,weights='wt'); x=pd.read_parquet(O+f'steps_{a}.parquet',filters=[('key','in',q.key.tolist())]); Z=pickle.load(open(O+f'overlay_{a}.pkl','rb')); ev=Z['events']; pin,res,v=pins(a); init(SIMB[a],Z['state'],a)
    for r in q.itertuples():
        rng=np.random.default_rng([{'A':1,'C':2}[a],251225,int(r.key)]); o=ev[rng.integers(len(ev))]; s=x[x.key==r.key][['u','v','w','edep','time']].reset_index(drop=True); t0=pin[int(o['ftst_x'])]+float(rng.choice(res)); seed=int(rng.integers(1<<31)); W=DG.digitise_event(s,o,t0,ADC[a],1/(1+YX[a]),v,np.random.default_rng(seed)); WW.append([W['x'],W['y']]); NN.append([Z['state']['noise'][p] for p in 'xy'])
    S.append(q)
np.savez_compressed(Q+'wf_digi.npz',W=np.array(WW,np.float32),noise=np.array(NN)); pd.concat(S,ignore_index=True).to_parquet(Q+'sel_digi.parquet')
