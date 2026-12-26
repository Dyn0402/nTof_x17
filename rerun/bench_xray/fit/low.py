"""low.py -- rows AL<V> (chamber A, 27 June scans, mesh voltage V) and BL<V> (chamber B, 22-23 June) for the scripts of this folder. `low.py get` (run with ~/.venvs/xrd/bin/python): pass-1 bundles and tables. `low.py find ROW...`: clusters_<row>.parquet in fit/."""
import os, sys
SA, SB = 'mx17_det3_saturday_scan_6-27-26', 'mx17_det2_det3_overnight_6-22-26'
def path(row): v = int(row[2:]); return (SA, f'hv_scan{"2" if v % 10 == 0 else ""}_resist_{v}V_drift_1000V', 'mx17_3') if row[0] == 'A' else (SB, f'resist_{v}V_drift_1000V', 'mx17_2')
ROWS = [f'AL{v}' for v in range(455, 490, 5)] + [f'BL{v}' for v in range(450, 490, 5)]
def patch(fb):
    o = fb.config
    def config(row):
        if len(row) < 4: return o(row)
        c = o('A1' if row[0] == 'A' else 'B'); c.RUN, c.SUB_RUN, _ = path(row); return c
    fb.config = config
if __name__ == '__main__' and sys.argv[1] == 'get':
    from XRootD import client
    H = 'root://eospublic.cern.ch/'; fs = client.FileSystem(H); B = '/eos/experiment/ntof/data/x17/cosmic_bench/Analysis_pass1/'; O = os.environ.get('WORK_DATA', '/media/ucla/work') + '/nTof_x17/bench_xray/fit/bundles/'; cp = client.CopyProcess()
    for r in ROWS:
        p = B + '/'.join(path(r)) + '/wft'; l = fs.dirlist(p + '/calib_bundle')[1]; print(r, [e.name for e in l] if l else 'NO BUNDLE')
        for e in l or []: os.makedirs(O + r, exist_ok=True); cp.add_job(H + p + '/calib_bundle/' + e.name, O + r + '/' + e.name, force=True)
        if l: cp.add_job(H + p + '/events.candidates.parquet', O + f'{r}_events.candidates.parquet', force=True)
    cp.parallel(4); cp.prepare(); print(cp.run()[0].message)
elif __name__ == '__main__' and sys.argv[1] == 'find':
    from run_points import *
    import uproot
    for row in sys.argv[2:]:
        c = fb.config(row); J = []
        for f, v in ((c.MX17_FEU_X, 'x'), (c.MX17_FEU_Y, 'y')):
            for p in subrun_files(c.BASE_PATH, c.RUN, c.SUB_RUN, f): n = uproot.open(p)['nt'].num_entries; J += [(row, p, f, v, i, min(i + 1500, n)) for i in range(0, n, 1500)]
        with ProcessPoolExecutor(3) as ex: d = pd.concat(ex.map(fb.job, J), ignore_index=True)
        d.to_parquet(f'{OUT}/clusters_{row}.parquet'); print(row, n, 'events', d.groupby('view').event_id.nunique().to_dict(), flush=True)
