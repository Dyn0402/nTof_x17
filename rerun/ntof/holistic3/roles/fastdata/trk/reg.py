import pandas as pd,glob,os,re
p='/tmp/fd_repo/rerun/ntof/ntof_registry.csv'; r=pd.read_csv(p,low_memory=False); r=r[~r.run.isin([39,40])]; q=pd.read_csv('reg_orig.csv',low_memory=False); q=q[(q.run==79)&(q.excluded==False)].head(1); L=[]
for f in sorted(glob.glob('runs/run_*/*/decoded_root/*_03.root')):
    m=re.search(r'run_(\d+)/(scint_dr800_A(\d+)_\d+_\d+)/.*datrun_(\d+_\w+?_\d+)_03.root',f); z=q.copy(); z['run']=int(m[1]); z['subrun']=m[2]; z['tag']=m[4]; z['latency']=35; z['n_samples']=32; z['a_x_conn8_dead']=False; z['noise_era']='quiet'
    for a in 'ABCD': z['resist_'+a]=int(m[3]); z['drift_'+a]=800
    L.append(z)
pd.concat([r]+L).to_csv(p,index=False); print(len(L),[ (int(z.run.iloc[0]),z.subrun.iloc[0],z.tag.iloc[0]) for z in L])
