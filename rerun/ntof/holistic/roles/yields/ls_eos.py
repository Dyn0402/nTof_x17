import sys,xio
from XRootD import client
fs=client.FileSystem('root://eospublic.cern.ch')
for p in sys.argv[1:]:
    s,l=fs.dirlist(p,1); print(p,s.message if not l else [(e.name,round(e.statinfo.size/1e9,2)) for e in list(l)][:25],len(list(l)) if l else 0)
