import sys,glob,os,io
sys.path+=glob.glob(os.path.expanduser("~/.venvs/xrd/lib/python3*/site-packages"))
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

def pre(xf,t,cols,s,e):
    import numpy as np
    R=[]
    for b in cols:
        B=t[b]; off=np.asarray(B.entry_offsets); j0=np.searchsorted(off,s,'right')-1; j1=np.searchsorted(off,e,'left'); R+=[(int(B.member('fBasketSeek')[j]),int(B.member('fBasketBytes')[j])) for j in range(j0,min(j1,B.member('fWriteBasket')))]
    xf.pre(R)
