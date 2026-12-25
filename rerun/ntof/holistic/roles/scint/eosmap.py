"""DREAM (run, subrun) -> n_TOF run(s) from the slim file names on EOS. -> submap.csv"""
import re,sys,glob,os,csv
sys.path+=glob.glob(os.path.expanduser('~/.venvs/xrd/lib/python3*/site-packages'))
from XRootD import client
fs=client.FileSystem('root://eospublic.cern.ch'); base='/eos/experiment/ntof/data/x17/july_beam/runs'
subs=sorted({re.match(r'trigtime_(run_\d+)_(.*)\.parquet',os.path.basename(f)).groups() for f in glob.glob('/media/ucla/work/ntof_pass2/ana/trigtime/trigtime_run*.parquet')})
w=csv.writer(open('submap.csv','w')); w.writerow(['run','subrun','ntof_runs'])
for r,s in subs:
    st,l=fs.dirlist(f'{base}/{r}/{s}/ntof_hits'); n=sorted({re.search(r'_(\d{6})\.root$',e.name).group(1) for e in (l or []) if re.search(r'_(\d{6})\.root$',e.name)}); w.writerow([r,s,';'.join(n)])
