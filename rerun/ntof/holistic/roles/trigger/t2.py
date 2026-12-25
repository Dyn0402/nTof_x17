import xio,uproot,sys,glob
from XRootD import client
from XRootD.client.flags import DirListFlags
fs=client.FileSystem('root://eospublic.cern.ch'); B='/eos/experiment/ntof/data/x17/full_sim/'
st,l=fs.dirlist(B); print([e.name for e in l])
for d in [e.name for e in l if 'g3163d6b' in e.name]:
    st,q=fs.dirlist(B+d,DirListFlags.STAT); q=sorted(q,key=lambda e:e.name); print(d,len(q),[(e.name,e.statinfo.size//10**6) for e in q[:3]],sum(e.statinfo.size for e in q)/1e9)
    r=[e.name for e in q if e.name.endswith('.root')]
    if r:
        f=uproot.open(xio.XF('root://eospublic.cern.ch/'+B+d+'/'+r[0])); print({k:f[k].num_entries for k in f.keys(cycle=False) if hasattr(f[k],'num_entries')})
        for k in f.keys(cycle=False):
            if hasattr(f[k],'num_entries'): print(k,[(b,str(f[k][b].typename),f[k][b].compressed_bytes//1000) for b in f[k].keys()])
