import sys
from XRootD import client
from XRootD.client.flags import DirListFlags
fs=client.FileSystem('root://eospublic.cern.ch')
def walk(d):
    st,l=fs.dirlist(d,DirListFlags.STAT)
    if not st.ok: print('ERR',d,st.message,file=sys.stderr); return
    for e in l:
        p=d+'/'+e.name
        if e.statinfo.flags&2: walk(p)
        else: print(p)
walk(sys.argv[1])
