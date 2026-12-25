"""common.py -- shared paths and the XRootD reader (XRootD borrowed from ~/.venvs/xrd, as team/trigger/xio.py does)."""
import sys, glob, os, io
sys.path += glob.glob(os.path.expanduser('~/.venvs/xrd/lib/python3*/site-packages'))
REPO='/home/dylan/PycharmProjects/nTof_x17'
sys.path.insert(0, REPO)
HERE=os.path.dirname(os.path.abspath(__file__))
OUTP='/media/dylan/data/x17/sept26_prelim'
EOS='/eos/experiment/ntof/data/x17/july_beam'
SRV='root://eospublic.cern.ch/'
class XF(io.RawIOBase):
    def __init__(s,path):
        from XRootD import client
        s.f=client.File(); st,_=s.f.open(SRV+'/'+path)
        if not st.ok: raise IOError(st.message)
        s.n=s.f.stat()[1].size; s.p=0; s.got=0
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def read(s,n=-1):
        if n<0: n=s.n-s.p
        st,d=s.f.read(s.p,n)
        if not st.ok: raise IOError(st.message)
        s.p+=len(d); s.got+=len(d); return d
    def readinto(s,b): d=s.read(len(b)); b[:len(d)]=d; return len(d)
_fs=None
def ls(d):
    """[(name,size,isdir)] or None"""
    global _fs
    from XRootD import client
    from XRootD.client.flags import DirListFlags
    if _fs is None: _fs=client.FileSystem('root://eospublic.cern.ch')
    st,l=_fs.dirlist(d,DirListFlags.STAT)
    if not st.ok: return None
    return [(e.name,e.statinfo.size,bool(e.statinfo.flags&2)) for e in l]
def subruns():
    import pandas as pd
    r=pd.read_csv(REPO+'/rerun/ntof/ntof_registry.csv')
    p=r[r.rclass=='production'][['run','subrun']].drop_duplicates()
    return [(f'run_{a}',b) for a,b in p.itertuples(index=False)]
