"""ff.py I N [MAX]: stage one (acquisition, arm), run the production driver of pass 2 on the listed events only, keep windows and seeds -> pl/<run>_<tag>_<arm>.pkl, fits in pl/*.parquet; files deleted"""
import sys,os,subprocess,pickle,shutil,glob,json; R='/home/dylan/PycharmProjects/nTof_x17'; sys.path[:0]=[R,R+'/rerun/ntof']; H='/media/ucla/work/ntof_pass2/holistic10/slope10/'; T=f'/dev/shm/slope10/'
import pandas as pd
def one(j,ev):
    run,sub=j.run.split('_')[1],'_'.join(j.run.split('_')[2:]); nm=f'{j.run}_{j.tag}_{j.arm}'; out=H+'plp/'+nm
    if os.path.exists(out+'.pkl'): return
    w=T+nm+'/'; sd=f'{w}runs/run_{run}/{sub}/'; f=dict(A=(3,4),C=(7,8),D=(1,2))[j.arm]; e=j.eos_dir; fn=f'Mx17_{sub}_datrun_{j.tag}'; os.makedirs(sd+'decoded_root'); os.makedirs(sd+'combined_hits_root'); os.makedirs(H+'pl',exist_ok=True)
    p=[os.path.dirname(e)+'/run_config.json',f'{w}runs/run_{run}/run_config.json',f'{e}/combined_hits_root_rr1_cm0/{fn}_feu-combined_hits.root',f'{sd}combined_hits_root/{fn}_feu-combined_hits.root']
    for x in f: p+=[f'{e}/decoded_root_fa80c06/{fn}_{x:02d}.root',f'{sd}decoded_root/{fn}_{x:02d}.root']
    r=subprocess.run([os.path.expanduser('~/.venvs/xrd/bin/python'),R+'/ntof_gamma_flash/eosget.py']+p,capture_output=True,text=True)
    if r.returncode: print('FAIL',nm,r.stdout[-300:],r.stderr[-300:],flush=True); shutil.rmtree(w); return
    open(w+'ev.txt','w').write('\n'.join(map(str,sorted(ev))))
    code=f'''
import sys,pickle; sys.path[:0]=[{R!r},{R+'/rerun/ntof'!r}]
from ntof_tracking import wft_beam as wb; import ntof_reco
ids=set({sorted(ev)!r}); o=wb.read_hits_tag
def rd(p,f): h=o(p,f); return h[h.eventId.isin(ids)]
wb.read_hits_tag=rd; o2=wb._windows_for_tag; o3=wb.seeds_from_hits_beam; keep=dict()
def wn(*a,**k): r=o2(*a,**k); pickle.dump(dict(pay=r,**keep),open({out+'.tmp'!r},'wb')); return r
def sd(df,pm,fx,fy,**k): keep.update(pos=pm,feu=(fx,fy)); return o3(df,pm,fx,fy,**k)
wb._windows_for_tag=wn; wb.seeds_from_hits_beam=sd
sys.argv=['x','--run',{run!r},'--subrun',{sub!r},'--arm',{j.arm!r},'--tag',{j.tag!r},'--bundle','/media/ucla/work/ntof_pass1/bundles/pf/{j.b}','--out',{out+'.parquet'!r},'--base',{w+'runs'!r},'--jobs','1','--events',{w+'ev.txt'!r}]
ntof_reco.main()
'''
    r=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True); shutil.rmtree(w)
    if r.returncode or not os.path.exists(out+'.tmp'): print('ERR',nm,r.stdout[-300:],r.stderr[-600:],flush=True); return
    os.rename(out+'.tmp',out+'.pkl'); print('ok',nm,r.stdout.strip().splitlines()[-1],flush=True)
i,n=int(sys.argv[1]),int(sys.argv[2]); J=pd.read_csv(H+'jobsp.csv'); E=pd.read_parquet(H+'evp.parquet')
for j in list(J.itertuples())[i::n][:int(sys.argv[3]) if len(sys.argv)>3 else None]: one(j,set(E.event_id[(E.run==j.run)&(E.tag==j.tag)&(E.arm==j.arm)].astype(int).tolist()))
