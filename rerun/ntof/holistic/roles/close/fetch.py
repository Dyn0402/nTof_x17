"""fetch.py -- waveforms (pedestal and common mode removed, as wft.io) of a random sample of pairs, read from EOS basket by basket -> wf_{sample}.npz + sel_{sample}.parquet.  The sample is drawn before anything is looked at.
off: |dt|>240, s<80 (25 A, 25 C); in: |dt|<120, s<80 (15+15); far: off time, s>120 (6+6), as reference; muon: beam-off s<80, 5 in + 5 off per chamber; one: single late tracks (6+6)"""
import sys,glob,os; sys.path+=glob.glob(os.path.expanduser('~/.venvs/xrd/lib/python3*/site-packages')); sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
import numpy as np,pandas as pd,io,time; from XRootD import client; from XRootD.client.flags import OpenFlags; from wft import io as wio; from concurrent.futures import ProcessPoolExecutor
O='/media/ucla/work/ntof_pass2/holistic/close/'; FEU={'A':(3,4),'C':(7,8)}
class XF(io.RawIOBase):
    def __init__(s,u): s.f=client.File(); st,_=s.f.open(u,OpenFlags.READ); assert st.ok,st.message; s.n=s.f.stat()[1].size; s.p=0
    def seek(s,o,w=0): s.p={0:o,1:s.p+o,2:s.n+o}[w]; return s.p
    def tell(s): return s.p
    def readable(s): return True
    def seekable(s): return True
    def read(s,n=-1):
        n=s.n-s.p if n is None or n<0 else min(n,s.n-s.p)
        if n<=0: return b''
        st,b=s.f.read(s.p,n); assert st.ok and len(b)==n,st.message; s.p+=n; return b
def get(j):
    d,run,sub,tag,arm,ev=j; R=[]
    for f in FEU[arm]:
        for k in range(3):
            try:
                class Q(wio.FeuReader): pass
                r=wio.FeuReader(XF(f'root://eospublic.cern.ch/{d}/decoded_root/Mx17_{sub}_datrun_{tag}_{f:02d}.root')); w=list(r.iter_events({int(ev)})); R.append((w[0][2].astype(np.float32),r.noise,w[0][1]) if w else None); break
            except Exception as e: err=repr(e)[:150]; time.sleep(2)
        else: R.append(None); print('FAIL',tag,f,err,flush=True)
    return R
def sample():
    b,c=pd.read_parquet(O+'pair_beam.parquet'),pd.read_parquet(O+'pair_cosmic.parquet'); s=lambda q,n:pd.concat([q[q.arm==a].sample(n,random_state=11) for a in 'AC']); A=abs(b.dt); B=abs(c.dt)
    return dict(off=s(b[(A>240)&(b.s<80)],25),**{'in':s(b[(A<120)&(b.s<80)],15)},far=s(b[(A>240)&(b.s>120)],6),muon=pd.concat([s(c[(B<120)&(c.s<80)],5),s(c[(B>240)&(c.s<80)],5)]))
if __name__=='__main__':
    reg=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv',low_memory=False).drop_duplicates('tag').set_index('tag').eos_dir
    for nm,q in sample().items():
        if os.path.exists(O+f'wf_{nm}.npz'): continue
        t=time.time(); q=q.reset_index(drop=True); js=[(reg[r.tag],r.run,r.subrun,r.tag,r.arm,r.event_id) for r in q.itertuples()]
        with ProcessPoolExecutor(6) as ex: R=list(ex.map(get,js))
        ok=[all(x is not None for x in r) for r in R]; print(nm,len(q),'complete',sum(ok),'%.0f s'%(time.time()-t),flush=True); q=q[ok].reset_index(drop=True); R=[r for r,o in zip(R,ok) if o]
        q['ftx']=[r[0][2] for r in R]; q.to_parquet(O+f'sel_{nm}.parquet'); np.savez_compressed(O+f'wf_{nm}.npz',W=np.array([[r[0][0],r[1][0]] for r in R]),noise=np.array([[r[0][1],r[1][1]] for r in R]))
