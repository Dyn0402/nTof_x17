import glob,uproot,re
B='/eos/experiment/ntof/data/x17/july_beam/runs/'
for r in ('run_71','run_75','run_76','run_77','run_161'):
    for f in sorted(glob.glob(B+r+'/*/decoded_root/*_03.root')):
        try:
            t=uproot.open(f)['nt']; ts=t['timestamp'].array(library='np'); print(r,f.split('/')[-3],re.search(r'_(\d{6}_\d\dH\d\d_\d{3})_',f)[1],t.num_entries,round(float(ts[-1]-ts[0])*1e-8,1),flush=True)
        except Exception as e: print(r,f.split('/')[-3],'ERR',str(e)[:60],flush=True)
