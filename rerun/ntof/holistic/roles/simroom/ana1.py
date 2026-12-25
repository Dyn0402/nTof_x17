"""ana1.py [dir] -- S1: triggers per nominal pulse (7e12 p) of the room samples at scint's per-bar edges, by capture place, with time shape and topology -> s1_table.csv, s1_time.csv, s1_volumes.csv
Weights: Phase-4 flux in the sampled window (yields/lib.Nn) / generated neutrons.  Arrival time = 19.5 m flight at the initial energy + the Geant4 time of the wall deposit."""
import sys,glob,re,numpy as np,pandas as pd; sys.path.insert(0,'../yields'); from lib import Nn
from ana2 import PE,WE
D=sys.argv[1] if len(sys.argv)>1 else 'test'; rng=np.random.default_rng(5); O=[]; TT=[]; V=[]
NW=dict(room=(1e-3,2),noroom=(1e-3,2),floor150=(1e-3,2),wide13=(1e-3,2),hyd005=(1e-3,2),pvc=(1e-3,2),roomhi=(2,1e5),roomfast=(1e5,2e7),notgt=(1e-3,2),b4c=(1e-3,2)); B=np.array([1,2,4,8,12,16,25,79.])
def place(v):
    v=str(v)
    if v.startswith('He3'): return 'capsule'
    if v.startswith(('LiqScint','BackScint','PlasticScint','LS_')): return 'counters'
    if v.startswith('Room') and v!='RoomWorld': return 'room'
    if v in('World','RoomWorld'): return 'air'
    if v in('','none'): return 'escaped'
    return 'chambers+frames'
def smear(x,r): return x*(1+r*rng.standard_normal(x.shape)/np.sqrt(np.maximum(x,.05)))
def load(k):
    fs=[f for f in sorted(glob.glob(f'{D}/{k}_*.parquet')) if re.fullmatch(rf'{k}_\d+',f.split('/')[-1][:-8])]; n=0; P=[]; C=[]
    for i,f in enumerate(fs):
        n+=int(open(f[:-8]+'_n.txt').read()); P.append(pd.read_parquet(f).assign(file=i)); C.append(pd.read_csv(f[:-8]+'_tally.csv',keep_default_na=False))
    if not n: return None
    return pd.concat(P,ignore_index=True),pd.concat(C),n
if __name__=='__main__':
  for k,(lo,hi) in NW.items():
    z=load(k)
    if z is None: continue
    d,c,n=z; W=Nn(lo,hi)/n; a=d.armID.to_numpy(int); G=smear(d[['g0','g1','g2','g3']].to_numpy(float),.08); P=smear(d[['pL','pR']].to_numpy(float),.06); ok=(G>=WE[a]).any(1)&(P>=PE[a]).any(1)
    q=d[ok].copy(); G,P=G[ok],P[ok]; q['t']=19.5*np.sqrt(5.2270e-9/q.neutron_E_eV)*1e3+q.tw*1e-6; q['pl']=q.capture_vol.map(place); q['w16']=G.max(1)>.76; q['ng2']=(G>=.285).sum(1)>=2; g=G.argmax(1); b=P.argmax(1); q['cross']=((g==0)&(b==1))|((g==3)&(b==0)); q['outer']=(g==0)|(g==3); q['trk']=q.nok>=1; q['nogas']=~(q.gas>0); q['inw']=q.tp<q.tw; q['P']=P.max(1); q=q[(q.t>=1)&(q.t<79)]
    for nm,s in [('all',q)]+[(p,q[q.pl==p]) for p in q.pl.unique()]+[('all not capsule',q[q.pl!='capsule'])]:
        N=len(s); 
        if N: O.append(dict(sample=k,place=nm,ngen=n,ntrig=N,per_pulse=N*W,err=N**.5*W,A=(s.armID==2).sum()*W,B=(s.armID==1).sum()*W,C=(s.armID==3).sum()*W,D=(s.armID==0).sum()*W,**{x:s[x].mean() for x in('trk','nogas','w16','ng2','cross','outer','inw')},Pgt7=(s.P>7).mean(),mean_t=s.t.mean()))
    h=np.histogram(q.t,B)[0]; TT.append(dict(sample=k,**{f'{B[i]:g}-{B[i+1]:g}':h[i]*W for i in range(len(h))}))
    c['v']=c.vol.str.replace(r'^Mech_.*','Mech',regex=True); x=c.groupby(['v','proc']).n.sum(); nt=q.assign(v=q.capture_vol.str.replace(r'^Mech_.*','Mech',regex=True)).groupby(['v','capture_proc']).size()
    x=pd.DataFrame(dict(per_pulse=x*W,trig=nt.rename_axis(['v','proc'])*W)).fillna(0); x['sample']=k; x['trig_per_capture']=x.trig/x.per_pulse; V.append(x.reset_index())
  O=pd.DataFrame(O); O.to_csv('s1_table.csv',index=False); print(O.round(3).to_string()); T=pd.DataFrame(TT); T.to_csv('s1_time.csv',index=False); print(T.round(1).to_string()); V=pd.concat(V); V.to_csv('s1_volumes.csv',index=False); print(V[V['sample']=='room'].sort_values('per_pulse',ascending=False).head(25).round(5).to_string())
