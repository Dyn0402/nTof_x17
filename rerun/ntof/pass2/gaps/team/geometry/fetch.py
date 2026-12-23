"""fetch.py <subrun> <dest> <feus>: xrootd copy of decoded files of run_149 from EOS (run with ~/.venvs/xrd python)."""
import sys,os,re
from XRootD import client
sub,dest,feus=sys.argv[1],sys.argv[2],sys.argv[3].split(',')
U='root://eospublic.cern.ch'; P=f'/eos/experiment/ntof/data/x17/july_beam/runs/run_149/{sub}/decoded_root'
s,l=client.FileSystem(U).dirlist(P); assert s.ok,s.message
os.makedirs(dest,exist_ok=True); c=client.CopyProcess(); c.parallel(4)
for e in l:
    m=re.search(r'_(\d\d)\.root$',e.name)
    if m and m[1] in feus: c.add_job(f'{U}/{P}/{e.name}',f'{dest}/{e.name}',force=True)
r0=c.prepare(); assert r0.ok; s,r=c.run(); assert s.ok and all(x['status'].ok for x in r),s.message
