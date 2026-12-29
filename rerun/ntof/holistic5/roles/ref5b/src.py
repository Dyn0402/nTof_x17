"""src.py -- proton pulses of the runs that are missing in the source list (PKUP/index trees on EOS) -> src.npz"""
import numpy as np,uproot,glob,sys
from XRootD import client
class XF:
    def __init__(s,u):
        s.f=client.File(); st,_=s.f.open(u)
        if not st.ok: raise IOError(st.message)
        s.n=s.f.stat()[1].size; s.p=0; s.closed=False
    def seek(s,o,w=0): s.p=o if w==0 else (s.p+o if w==1 else s.n+o); return s.p
    def tell(s): return s.p
    def read(s,n=-1):
        n=s.n-s.p if n<0 else n; st,d=s.f.read(s.p,n)
        if not st.ok: raise IOError(st.message)
        s.p+=len(d); return bytes(d)
    def readable(s): return True
    def seekable(s): return True
    def close(s): s.closed=True
have={int(f[-10:-4]) for f in glob.glob('/media/ucla/work/ntof_pass2/holistic2/lifetime/red/lt_*.npz')}; O=[]
for r in range(224516,224716):
    if r in have: continue
    try:
        f=uproot.open(XF(f'root://eospublic.cern.ch//eos/experiment/ntof/processing/official/done/run{r}.root')); a=f['PKUP'].arrays(['PulseIntensity','psTime'],library='np'); t=a['psTime']/1e9; q=a['PulseIntensity']/7e12; k=t>1e6; O.append(np.c_[t[k],q[k],np.full(k.sum(),r)]); print(r,k.sum(),q[k].sum().round(1),t[k].min() if k.any() else '',flush=True)
    except Exception as e: print(r,'--',type(e).__name__,str(e)[:60].replace('\n',' '),flush=True)
np.savez('src.npz',S=np.concatenate(O)) if O else print('none')
