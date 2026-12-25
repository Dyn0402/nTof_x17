"""XRootD reader for uproot with vector prefetch of the baskets of an entry range."""
import sys,glob,os,bisect,numpy as np
sys.path+=glob.glob(os.path.expanduser('~/.venvs/xrd/lib/python3*/site-packages'))
from XRootD import client
from xio import XF
class XV(XF):
    def __init__(s,url): super().__init__(url); s.c={}; s.k=[]
    def prefetch(s,branches,a,b):
        s.c={}; ch=[]
        for br in branches:
            e=br.entry_offsets
            for i in range(len(e)-1):
                if e[i+1]>a and e[i]<b:
                    o=int(br.member('fBasketSeek')[i]); n=int(br.member('fBasketBytes')[i])
                    if n>0: ch.append((o,n))
        ch.sort()
        for i in range(0,len(ch),256):
            st,r=s.f.vector_read(ch[i:i+256])
            if not st.ok: raise IOError(st.message)
            for x in r.chunks: s.c[x.offset]=bytes(x.buffer); s.got+=x.length
        s.k=sorted(s.c)
    def read(s,n=-1):
        if s.k and n>=0:
            i=bisect.bisect_right(s.k,s.p)-1
            if i>=0:
                o=s.k[i]; d=s.c[o]
                if s.p+n<=o+len(d): r=d[s.p-o:s.p-o+n]; s.p+=n; return r
        return super().read(n)
def opn(run):
    import uproot
    x=XV(f'root://eospublic.cern.ch//eos/experiment/ntof/processing/official/done/run{run}.root'); return x,uproot.open(x)
def arr(x,t,cols,a,b):
    B=[t[c] for c in cols]; x.prefetch(B,a,b); return {c:t[c].array(library='np',entry_start=a,entry_stop=b) for c in cols}
