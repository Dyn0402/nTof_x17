import sys
from XRootD import client
fs=client.FileSystem('root://eospublic.cern.ch')
for p in sys.argv[1:]:
    s,l=fs.dirlist(p,2);print(p,s.message.strip(),[(e.name,e.statinfo.size if e.statinfo else '') for e in l] if l else None)
