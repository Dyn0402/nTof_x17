"""cm.py -- paths and the XRootD reader of this referee."""
import sys,glob,os,io
sys.path+=glob.glob(os.path.expanduser('~/.venvs/xrd/lib/python3*/site-packages'))
REPO='/home/dylan/PycharmProjects/nTof_x17'; H2='/media/ucla/work/ntof_pass2/holistic2'; R4='/media/dylan/data/x17/holistic2/tables/stage3_r4/'; VT='/media/ucla/work/ntof_pass2/stage3_vt/'; TR=H2+'/tables/triggers/'
EOS='/eos/experiment/ntof/data/x17/july_beam'
class XF(io.RawIOBase):
    def __init__(s,p):
        from XRootD import client
        s.f=client.File(); st,_=s.f.open('root://eospublic.cern.ch/'+p)
        if not st.ok: raise IOError(st.message)
        s.n=s.f.stat()[1].size; s.p=0; s.got=0; s.c={}
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def read(s,n=-1):
        if n<0: n=s.n-s.p
        if s.p in s.c and len(s.c[s.p])>=n: d=s.c.pop(s.p)[:n]; s.p+=n; return d
        st,d=s.f.read(s.p,n)
        if not st.ok: raise IOError(st.message)
        s.p+=len(d); s.got+=len(d); return d
    def readinto(s,b): d=s.read(len(b)); b[:len(d)]=d; return len(d)
def prefetch(x,branches):
    """vector read of all baskets of the branches into the cache of x"""
    v=[]
    for b in branches:
        n=b.num_baskets; v+=list(zip(b.member('fBasketSeek')[:n].tolist(),b.member('fBasketBytes')[:n].tolist()))
    v=sorted((int(a),int(l)) for a,l in v if 0<l<2000000)
    for i in range(0,len(v),256):
        st,r=x.f.vector_read(v[i:i+256])
        if not st.ok: raise IOError(st.message)
        for q in r.chunks: x.c[q.offset]=bytes(q.buffer); x.got+=q.length
def ls(d):
    from XRootD import client
    from XRootD.client.flags import DirListFlags
    st,l=client.FileSystem('root://eospublic.cern.ch').dirlist(d,DirListFlags.STAT)
    return [(e.name,e.statinfo.size) for e in l] if st.ok else None
