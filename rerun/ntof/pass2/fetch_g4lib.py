"""fetch_g4lib.py <EOS angle_scale subdir> <local dir under g4lib2> <k> <n> -- copy Geant4 reductions from EOS to $WORK_DATA/ntof_pass2/g4lib2 (part k of n; 0 1 = all, and check sizes).  Run with ~/.venvs/xrd/bin/python."""
import sys,os; from XRootD import client; from XRootD.client.flags import DirListFlags
B='/eos/experiment/ntof/data/x17/full_sim/angle_scale/'; L='/media/ucla/work/ntof_pass2/g4lib2/'
sub,dst=sys.argv[1:3]; k,n=int(sys.argv[3]),int(sys.argv[4])
st,l=client.FileSystem('root://eospublic.cern.ch').dirlist(B+sub,DirListFlags.STAT); size={e.name:e.statinfo.size for e in l}
os.makedirs(L+dst,exist_ok=True); todo=[f for f in sorted(size)[k::n] if not(os.path.exists(f'{L}{dst}/{f}') and os.path.getsize(f'{L}{dst}/{f}')==size[f])]
if todo:
    c=client.CopyProcess()
    for f in todo: c.add_job(f'root://eospublic.cern.ch/{B}{sub}/{f}',f'{L}{dst}/{f}',force=True)
    c.prepare(); c.run()
bad=[f for f in size if os.path.exists(f'{L}{dst}/{f}')==False or os.path.getsize(f'{L}{dst}/{f}')!=size[f]] if n==1 else []
print(sub,len(size),'fetched',len(todo),'bad',len(bad))
