import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic2/eblock/code','/media/ucla/work/ntof_pass2/holistic2/eblock']
import resource,glob,numpy as np
M=lambda s:print(s,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,'MB peak',open('/proc/self/statm').read().split()[1],flush=True)
import wft.io as wio; from rerun.ntof.ringing import live_cm as L; import recov,statelib
L.install(); M('import'); f=glob.glob('/media/ucla/work/ntof_pass1/runs/run_145/stat090_0000/decoded_root/*_003_03.root')[0]
r=wio.FeuReader(f); M('reader+ref'); W=[]; print(r.n_entries)
for lo in range(0,r.n_entries,400):
    a=r.tree.arrays(['eventId','amplitude'],entry_start=lo,entry_stop=min(lo+400,r.n_entries),library='np')
    for x in a['amplitude']:
        if len(x)==r.n_sample*512: W.append(np.clip(np.round(L.dnoise(x.reshape(-1,512).astype(np.float32))*4),0,255).astype(np.uint8))
M('read'); k='run_145_stat090_0000_260805_14H06_003_3'; f=glob.glob('../state/'+k+'.npz')[0]
z=statelib.load(f,lite=True); M('load lite'); z=statelib.load(f); M('load full'); recov.fit(z,cls='ded'); M('fit')
