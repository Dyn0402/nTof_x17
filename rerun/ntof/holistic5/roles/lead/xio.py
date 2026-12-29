"""lx_reduce.py RUN NBUNCH OUTDIR [skipbunch] -- (runs on lxplus) all wall-group x plastic pulse pairs after 0.8 ms from the full n_TOF trees.
out: pairs_<run>.npz: bunch,t_us(wall),dt_ns(plastic-wall),arm,grp,bar,w_mV(top+bottom),p_mV ; index arrays (bunch,PI,psTime,time,date,pspulse); hw/hp = singles counts per arm vs time."""
import sys,os,time,io,numpy as np,uproot
from XRootD import client
class XF(io.RawIOBase):
    def __init__(s,url):
        s.f=client.File(); st,_=s.f.open(url)
        if not st.ok: raise IOError(st.message)
        s.n=s.f.stat()[1].size; s.p=0; s.c={}
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def pre(s,rs):
        s.c={}; big=[x for x in rs if x[1]>1900000]; rs=[x for x in rs if x[1]<=1900000]
        for o,n in big:
            st,d=s.f.read(o,n)
            if not st.ok: raise IOError(st.message)
            s.c[o]=d
        for i in range(0,len(rs),500):
            st,v=s.f.vector_read(rs[i:i+500])
            if not st.ok: raise IOError(st.message)
            for c in v.chunks: s.c[c.offset]=c.buffer
    def read(s,n=-1):
        if n<0: n=s.n-s.p
        d=s.c.get(s.p)
        if d is not None and len(d)>=n: d=d[:n]
        else:
            st,d=s.f.read(s.p,n)
            if not st.ok: raise IOError(st.message)
        s.p+=len(d); return d
    def readinto(s,b): d=s.read(len(b)); b[:len(d)]=d; return len(d)
def url(r):
    fs=client.FileSystem('root://eospublic.cern.ch')
    for p in (f'/eos/experiment/ntof/processing/official/done/run{r}.root',f'/eos/experiment/ntof/data/x17/reproc/prod_v12/{r}',f'/eos/experiment/ntof/data/x17/reproc/prod_v12/{r}/completed/{r}',f'/eos/experiment/ntof/processing/official/completed/{r}',f'/eos/experiment/ntof/processing/official/completed/{r}/completed/{r}',f'/eos/experiment/ntof/data/x17/reproc/prod_v11/{r}'):
        st,i=fs.stat(p)
        if not st.ok: continue
        if p.endswith('.root'):
            if i.size>1e4 and 'PKUP' in uproot.open(XF('root://eospublic.cern.ch/'+p)): return [p]
            continue
        st,l=fs.dirlist(p)
        f=sorted(p+'/'+e.name for e in l if e.name.endswith('.root') and e.name.startswith('run'))
        if f: return f
    raise IOError('no file for '+str(r))
