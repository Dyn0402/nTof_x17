"""get_bundles.py -- pass-1 calibration bundle and event tables of every row from EOS -> fit/bundles/ (run with ~/.venvs/xrd/bin/python)"""
from XRootD import client
import os
H='root://eospublic.cern.ch/'; fs=client.FileSystem(H); B='/eos/experiment/ntof/data/x17/cosmic_bench/Analysis_pass1/'; O=os.environ.get('WORK_DATA','/media/ucla/work')+'/nTof_x17/bench_xray/fit/bundles/'
R={'A1':'mx17_det3_saturday_scan_6-27-26/long_run_resist_490V_drift_1000V/mx17_3','A2':'mx17_det3_p2_det1_overnight_6-27-26/long_run_p2_det1_sanity_check/mx17_3','B':'mx17_det2_det3_overnight_6-22-26/long_run/mx17_2','A3':'mx17_det2_det3_overnight_6-22-26/long_run/mx17_3','C':'mx17_det6_det7_overnight_6-26-26/long_run/mx17_6','D':'mx17_det6_det7_overnight_6-26-26/long_run/mx17_7','E':'mx17_det4_day_6-24-26/long_run/mx17_4'}
cp=client.CopyProcess()
def walk(p,o):
    for e in fs.dirlist(p,client.flags.DirListFlags.STAT)[1] or []:
        if e.statinfo.flags & 2: walk(p+'/'+e.name,o+'/'+e.name)
        else: os.makedirs(o,exist_ok=True); cp.add_job(H+p+'/'+e.name,o+'/'+e.name,force=True)
for k,r in R.items():
    walk(B+r+'/wft/calib_bundle',O+k)
    for f in ('events.parquet','events.candidates.parquet'): cp.add_job(H+B+r+'/wft/'+f,O+f'{k}_{f}',force=True)
cp.parallel(4);cp.prepare();s,r=cp.run();print(s.message,[x['status'].message for x in r if not x['status'].ok])
