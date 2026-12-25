"""file-like XRootD reader for uproot (run with the repo venv; XRootD module borrowed from ~/.venvs/xrd)"""
import sys,glob,os,io
sys.path+=glob.glob(os.path.expanduser('~/.venvs/xrd/lib/python3*/site-packages'))
from XRootD import client
class XF(io.RawIOBase):
    def __init__(s,url):
        s.f=client.File(); st,_=s.f.open(url)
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
LIB='root://eospublic.cern.ch//eos/experiment/ntof/data/x17/full_sim/neutrons_thermal_ear2_he055e49/'
