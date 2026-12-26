#!/bin/bash
# fetch B's waveforms and the hits of run_147/stat090_0003 (3.4 GB) from EOS
S=root://eospublic.cern.ch//eos/experiment/ntof/data/x17/july_beam/runs/run_147/stat090_0003; D=/media/ucla/work/ntof_pass2/holistic2/bdrift/runs/run_147/stat090_0003
~/.venvs/xrd/bin/python - "$S" "$D" <<'P'
import sys,os,subprocess
from XRootD import client
S,D=sys.argv[1:]; u='root://eospublic.cern.ch'; p=S[len(u)+1:]; fs=client.FileSystem(u); cp=client.CopyProcess(); n=0
for d in ('decoded_root','combined_hits_root'):
    s,l=fs.dirlist(p+'/'+d,2)
    for e in l:
        if d=='decoded_root' and not e.name[-8:] in('_05.root','_06.root'): continue
        t=f'{D}/{d}/{e.name}'
        if os.path.exists(t): continue
        cp.add_job(f'{S}/{d}/{e.name}',t); n+=1
cp.prepare(); print(n,cp.run()[0])
P
