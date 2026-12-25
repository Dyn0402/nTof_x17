"""XRootD reader for uproot with a vector-read prefetch of the baskets of chosen branches."""
import sys,glob,os,io
sys.path+=glob.glob(os.path.expanduser('~/.venvs/xrd/lib/python3*/site-packages'))
from XRootD import client
import numpy as np
class XF(io.RawIOBase):
    def __init__(s,url):
        s.f=client.File(); st,_=s.f.open(url)
        if not st.ok: raise IOError(st.message)
        s.n=s.f.stat()[1].size; s.p=0; s.got=0; s.c=[];
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def read(s,n=-1):
        if n<0: n=s.n-s.p
        for a,b in s.c:
            i=np.searchsorted(a,s.p,'right')-1
            if i>=0 and s.p+n<=a[i]+len(b[i]): d=b[i][s.p-a[i]:s.p-a[i]+n]; s.p+=n; return d
        st,d=s.f.read(s.p,n)
        if not st.ok: raise IOError(st.message)
        s.p+=len(d); s.got+=len(d); return d
    def readinto(s,b): d=s.read(len(b)); b[:len(d)]=d; return len(d)
    def prefetch(s,tree,branches,e0,e1):
        ch=[]
        for br in branches:
            b=tree[br]; en=np.asarray(b.member('fBasketEntry'))[:b.member('fWriteBasket')+1]; sk=np.asarray(b.member('fBasketSeek')); by=np.asarray(b.member('fBasketBytes'))
            for i in range(b.member('fWriteBasket')):
                if en[i+1]>e0 and en[i]<e1: ch.append((int(sk[i]),int(by[i])))
        ch.sort(); m=[]                                  # merge neighbours, split at 2 MB
        for o,l in ch:
            if m and o-(m[-1][0]+m[-1][1])<20000 and o+l-m[-1][0]<1_900_000: m[-1][1]=o+l-m[-1][0]
            else: m.append([o,l])
        A=[];B=[]
        for o,l in [c for c in m if c[1]>1_900_000]:
            st,v=s.f.read(o,l); A.append(o); B.append(v); s.got+=l
        m=[c for c in m if c[1]<=1_900_000]
        for i in range(0,len(m),200):
            st,v=s.f.vector_read([tuple(x) for x in m[i:i+200]])
            if not st.ok: raise IOError(st.message)
            for c in v.chunks: A.append(c.offset); B.append(bytes(c.buffer)); s.got+=c.length
        o=np.argsort(A); s.c=[(np.array(A)[o],[B[i] for i in o])]
