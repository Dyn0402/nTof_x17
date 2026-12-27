"""fetch.py RUN SUB TAG OUTDIR FEU... -- decoded waveforms of one acquisition from EOS (decoded_root_fa80c06 when it exists), adler32 checked"""
import sys,os
from XRootD import client
run,sub,tag,out=sys.argv[1:5]; out=os.path.abspath(out); feus=sys.argv[5:]; H='root://eospublic.cern.ch'; fs=client.FileSystem(H); b=f'/eos/experiment/ntof/data/x17/july_beam/runs/{run}/{sub}/'
for d in ('decoded_root_fa80c06','decoded_root'):
    st,l=fs.dirlist(b+d); n=[e.name for e in l] if st.ok else []; w=[x for x in n if any(x.endswith(f'_{tag}_{int(f):02d}.root') for f in feus)]
    if len(w)==len(feus): break
else: sys.exit(f'missing {run} {sub} {tag}: {len(w)}')
os.makedirs(out,exist_ok=True); cp=client.CopyProcess()
for x in w: cp.add_job(f'{H}/{b}{d}/{x}',f'{out}/{x}',checksummode='end2end',checksumtype='adler32',force=True)
cp.prepare(); st,res=cp.run(); bad=[r for r in res if not r['status'].ok]; print(run,sub,tag,d,'copied',len(res)-len(bad),'bad',bad)
sys.exit(bool(bad))
