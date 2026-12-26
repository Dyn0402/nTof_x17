"""dttest.py A|C N -- the same simulated electrons on the same triggers, digitised with the old and the patched x-y offset, reconstructed; x-y column-time difference and t0x-t0y per clock-phase class, against the data. -> dttest_{arm}.csv"""
import os,sys,pickle; Qd='/media/ucla/work/ntof_pass2/holistic2/csecond/'; arm,N=sys.argv[1],int(sys.argv[2]); os.environ['CSBASE']='/media/ucla/work/ntof_pass2/overlay_runs/'; sys.path.insert(0,Qd); from dgc2 import *
import importlib.util as iu; sp=iu.spec_from_file_location('dnew',Qd+'patch/b/ntof_cosmics/g4_digi/digitise.py'); NW=iu.module_from_spec(sp); sp.loader.exec_module(NW)
D=P+'/holistic/digi/'; Z=pickle.load(open(D+f'overlay_{arm}.pkl','rb')); s=pd.read_parquet(D+f'sel_{arm}.parquet'); s=s[s.kind=='lone_p'].iloc[-9000:-9000+N]; x=pd.read_parquet(D+f'steps_{arm}.parquet'); k=x.key.to_numpy(); pin,res,v=pins(arm); init(SIMB[arm],Z['state'],arm); NW._ST.clear(); NW._ST.update(DG._ST); R=[]
old=lambda ov,d:-18.8
from wft import io as wio
def med(q): q=np.asarray(q,float); c=np.cumsum(q)/q.sum(); return np.interp(.5,c,60*(np.arange(len(q))+.5))
for q in s.itertuples():
    i,j=np.searchsorted(k,[q.key,q.key+1]); rng=np.random.default_rng(int(q.key)); o=Z['events'][rng.integers(len(Z['events']))]; t0=pin[int(o['ftst_x'])]+float(rng.choice(res)); sd=int(rng.integers(1<<31)); fd=int(o['ftst_x'])-int(o['ftst_y']); st=x.iloc[i:j][['u','v','w','edep','time']].reset_index(drop=True)
    for nm in ('old','patched'):
        M=DG if nm=='old' else NW; W=M.digitise_event(st,o,t0,ADC[arm],1/(1+YX[arm]),v,np.random.default_rng(sd)); r=DG.reco_event(1,W,dict(x=int(o['ftst_x']),y=int(o['ftst_y']))); g=good(r['cand']) if r else []
        if g: a,b=g[0]; R.append(dict(v=nm,fd=fd,dt0=a['t0']-b['t0'],tc=a['t0']+med(a['q_profile'])-b['t0']-med(b['q_profile'])+10*fd))
R=pd.DataFrame(R); X=R.groupby(['v','fd']).agg(n=('tc','size'),dt0=('dt0','median'),tc=('tc','median'),tc_width=('tc',lambda q:np.diff(np.percentile(q,[16,84]))[0]/2)).round(1); print(arm); print(X.to_string()); X.to_csv(O+f'dttest_{arm}.csv')
