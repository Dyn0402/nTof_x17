#!/usr/bin/env python3
"""mirror_row.py <manifest key> <mirror root> -- copy from EOS what the waveform cache of one pass-1 row needs
(../mirror.py for any row): run_config.json, the M3 v2 rays, the rr1 decode of the row's two FEUs and its audit, and the
pass-1 alignment and bundle.  Files land at <mirror root>/<same EOS path> (xrootd, adler32 checked).
Run with ~/.venvs/xrd/bin/python and a Kerberos ticket."""
import csv
import os
import sys

from XRootD import client

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
URL = 'root://eospublic.cern.ch'
CB = '/eos/experiment/ntof/data/x17/cosmic_bench'
key, root = sys.argv[1], sys.argv[2]
row = [r for r in csv.DictReader(open(f'{REPO}/mx_june_wft/condor/campaign_manifest.csv')) if r['key'] == key][0]
run, sub, det = row['run'], row['subrun'], row['det']
FEUS = tuple(f'_{int(row[k]):02d}.' for k in ('feu_x', 'feu_y'))
fs = client.FileSystem(URL)


def ls(p):
    st, l = fs.dirlist(p, client.flags.DirListFlags.STAT)
    return [(e.name, e.statinfo.size, bool(e.statinfo.flags & client.flags.StatInfoFlags.IS_DIR)) for e in l] if st.ok else []


def tree(p):
    for n, s, d in ls(p):
        if d:
            yield from tree(f'{p}/{n}')
        else:
            yield f'{p}/{n}', s


rd = row['eos_run_dir']
want = [(f'{rd}/run_config.json', None)]
want += [(f'{rd}/{sub}/m3_tracking_root_v2/{n}', s) for n, s, d in ls(f'{rd}/{sub}/m3_tracking_root_v2') if not d]
want += [(f'{rd}/{sub}/decoded_root_fa80c06/{n}', s) for n, s, d in ls(f'{rd}/{sub}/decoded_root_fa80c06') if n.endswith('.root') and any(f in n for f in FEUS)]
ad = f'{CB}/x17rerun/decode_audit/{run}/{sub}'
want += [(f'{ad}/{n}', s) for n, s, d in ls(ad) if n.endswith('.npz') and any(f in n for f in FEUS)]
p1 = f'{CB}/Analysis_pass1/{run}/{sub}/{det}/wft'
want += list(tree(f'{p1}/alignment')) + list(tree(f'{p1}/calib_bundle'))
cp = client.CopyProcess()
n = tot = 0
for src, size in want:
    dst = root + src
    if size is not None and os.path.exists(dst) and os.path.getsize(dst) == size:
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cp.add_job(URL + '/' + src, dst, force=True, checksummode='end', checksumtype='adler32')
    n += 1
    tot += size or 0
print(f'{key}: {n} files, {tot / 1e9:.1f} GB to copy (FEUs {FEUS})', flush=True)
cp.prepare()
st, res = cp.run()
bad = [r for r in res if not r['status'].ok]
print('done', st, 'failed', len(bad))
sys.exit(1 if bad else 0)
