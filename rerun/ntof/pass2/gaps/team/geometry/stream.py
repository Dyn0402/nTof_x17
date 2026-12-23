"""stream.py: for each run_149 sub-run fetch D and B raw files, extract clean D events and B-D line events of B, remove the local copy."""
import subprocess,shutil,sys,os,time
from rawspeed import *; from rawspeed import _file
L=pd.read_parquet(W0/'ntof_pass2/d239/lines/bd_lines.parquet'); L=L[L.run=='run_149']; subs=L.subrun.value_counts()
subs=[s for s in subs.index]; n0,n1=int(sys.argv[1]),int(sys.argv[2]); st=H/'stage'; base=str(st)+'/'
os.environ['WFT_BEAM_BASE']=base; (st/'run_149').mkdir(parents=True,exist_ok=True); shutil.copy(W0/'ntof_pass1/runs/run_149/run_config.json',st/'run_149')
from ntof_tracking import wft_beam as wb; from wft import io as wio
for s in subs[n0:n1]:
    if (H/f'raw_run_149_{s}_By.npz').exists(): continue
    t0=time.time(); d=st/f'run_149/{s}/decoded_root'
    if subprocess.run([os.path.expanduser('~/.venvs/xrd/bin/python'),str(H/'fetch.py'),s,str(d),'01,02,05,06']).returncode: print('fetch failed',s,flush=True); shutil.rmtree(d,ignore_errors=True); continue
    t1=time.time()
    for arm in 'DB':
        cfg=wb.beam_config(arm,'run_149',s); pm=wio.strip_position_map(cfg)
        for p,feu in (('x',cfg.MX17_FEU_X),('y',cfg.MX17_FEU_Y)):
            o=[]
            for f in wio.subrun_files(base,'run_149',s,feu):
                t=wio.file_tag(f); w=set(L[(L.subrun==s)&(L.tag==t)].event_id.astype(int)); z=W0/f'ntof_pass1/vt_npz/run_149/{s}/vt_run_149_{s}_{t}_D.npz'
                if arm=='D' and z.exists(): w|=set(np.load(z)['eid'].tolist())
                if w: o+=_file((f,pm[feu],w,t))
            if o: pack(o,H/f'raw_run_149_{s}_{arm}{p}.npz')
    shutil.rmtree(st/f'run_149/{s}'); print(s,len(o),round(t1-t0),round(time.time()-t1),flush=True)
