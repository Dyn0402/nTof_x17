"""fetch.py -- bench waveforms and pass-1 tables from EOS (xrootd, checksum verified) to $WORK_DATA/nTof_x17/bench_xray/{june_tests,pass1}; run with ~/.venvs/xrd/bin/python"""
import os, sys
from XRootD import client
H = 'root://eospublic.cern.ch/'; B = '/eos/experiment/ntof/data/x17/cosmic_bench/'; O = os.environ.get('WORK_DATA', '/media/ucla/work') + '/nTof_x17/bench_xray/'
fs = client.FileSystem(H)
ROWS = {'A2': ('mx17_det3_p2_det1_overnight_6-27-26/long_run_p2_det1_sanity_check', ['mx17_3']), 'A1': ('mx17_det3_saturday_scan_6-27-26/long_run_resist_490V_drift_1000V', ['mx17_3']),
        'B': ('mx17_det2_det3_overnight_6-22-26/long_run', ['mx17_2', 'mx17_3']), 'CD': ('mx17_det6_det7_overnight_6-26-26/long_run', ['mx17_6', 'mx17_7']),
        'E': ('mx17_det4_day_6-24-26/long_run', ['mx17_4']), 'A0': ('mx17_det3_day_6-25-26/long_run', ['mx17_3'])}
FEU = {'A1': ('07', '08'), 'A2': ('07', '08'), 'B': ('03', '04', '06', '08'), 'CD': ('03', '04', '06', '08'), 'E': ('06', '08'), 'A0': ('07', '08', '06', '04', '03')}  # the strips of the chambers; not the reference planes (01) or the P2 boards
def ls(p): st, l = fs.dirlist(p, client.flags.DirListFlags.STAT); return [(e.name, e.statinfo.size) for e in l] if l else []
cp = client.CopyProcess(); tot = 0; dry = '-n' in sys.argv
for r in [a for a in sys.argv[1:] if a != '-n']:
    p, det = ROWS[r]; L = []
    for d in ('decoded_root', 'm3_tracking_root_v2'):
        for f, s in ls(B + f'june_tests/{p}/{d}'):
            if f.endswith('.root') and not (d == 'decoded_root' and f[-7:-5] not in FEU[r]): L.append((f'june_tests/{p}/{d}/{f}', s))
    L.append((f'june_tests/{p.split("/")[0]}/run_config.json', 0))
    for m in det:
        for f in ('events.parquet', 'events.candidates.parquet'): L.append((f'Analysis_pass1/{p}/{m}/wft/{f}', 0))
    for f, s in L:
        o = O + f; tot += s
        if os.path.exists(o) and (not s or os.path.getsize(o) == s): continue
        os.makedirs(os.path.dirname(o), exist_ok=True)
        if not dry: cp.add_job(H + B + f, o, force=True, checksummode='end2end', checksumtype='adler32')
    print(r, len(L), 'files', round(sum(s for _, s in L) / 1e9, 1), 'GB', ls(B + f'june_tests/{p}')[:12])
if not dry: cp.parallel(4); cp.prepare(); st, res = cp.run(); print(st.message); print([x['status'].message for x in res if not x['status'].ok])
