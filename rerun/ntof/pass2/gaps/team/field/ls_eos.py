import sys,json
from XRootD import client
from XRootD.client.flags import DirListFlags
fs=client.FileSystem('root://eospublic.cern.ch'); R='/eos/experiment/ntof/data/x17/july_beam/runs'
for r in sys.argv[1:]:
    st,l=fs.dirlist(f'{R}/run_{r}',DirListFlags.STAT)
    if not st.ok: print(r,st.message); continue
    subs=[e.name for e in l if e.statinfo.flags&2]; print('run',r,len(subs),[e.name for e in l if not e.statinfo.flags&2][:6])
    for s in subs[:3]+subs[-1:]:
        st,q=fs.dirlist(f'{R}/run_{r}/{s}',DirListFlags.STAT); o=[]
        for e in q:
            if e.statinfo.flags&2:
                st,z=fs.dirlist(f'{R}/run_{r}/{s}/{e.name}',DirListFlags.STAT); o.append(f'{e.name}:{len(list(z))}f/{sum(x.statinfo.size for x in z)/1e9:.2f}GB')
        print('  ',s,o)
