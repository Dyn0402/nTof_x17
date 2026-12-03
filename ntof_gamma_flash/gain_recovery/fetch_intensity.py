"""fetch_intensity.py -- per-trigger proton-pulse intensity for every pass-1 sub-run, from the EOS slim files.

The track tables carry `bunch` (index of the n_TOF pulse within an n_TOF run) but not the intensity, and `bunch`
restarts at 1 in every n_TOF run (a sub-run can span two slim files).  The slim ROOT files on EOS
(`runs/<run>/<sub>/ntof_hits/ntof_hits_<run>_<sub>_<ntofrun>.root`) hold the `events` tree (eventId, bunch, is_flash)
and the `bunches` tree (bunch, has_beam, intensity_e10, fitted).  Only these two trees are read, through
xrd_file.XrdFile (a few MB per file instead of 95 MB).

Output: <out>/intensity_<run>_<sub>.parquet with eventId, ntof_run, bunch, intensity_e10, has_beam, fitted.

    ../../.venv/bin/python fetch_intensity.py [--out DIR] [--tracks DIR] [--jobs 8]
"""
import argparse, glob, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xrd_file  # noqa: E402

EOS = '/eos/experiment/ntof/data/x17/july_beam/runs'
WORK = os.environ.get('WORK_DATA', '/media/ucla/work')


def ls(path):
    from XRootD import client
    st, lst = client.FileSystem('root://eospublic.cern.ch').dirlist(path)
    if not st.ok:
        raise IOError(st.message)
    return [e.name for e in lst]


def one(run, sub, out):
    dst = out / f'intensity_{run}_{sub}.parquet'
    if dst.exists():
        return run, sub, 'cached'
    parts = []
    names = [n for n in ls(f'{EOS}/{run}/{sub}/ntof_hits') if n.startswith('ntof_hits_') and n.endswith('.root')]
    for n in sorted(names):
        nr = int(re.search(r'_(\d+)\.root$', n).group(1))
        f = xrd_file.open_root(f'{EOS}/{run}/{sub}/ntof_hits/{n}')
        ev = f['events'].arrays(['eventId', 'bunch'], library='pd')
        bu = f['bunches'].arrays(['bunch', 'has_beam', 'intensity_e10', 'fitted'], library='pd')
        ev = ev.merge(bu, on='bunch', how='left')
        ev['ntof_run'] = nr
        parts.append(ev)
    d = pd.concat(parts, ignore_index=True)
    d.to_parquet(dst)
    return run, sub, f'{len(d)} ev, {len(names)} slim'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=f'{WORK}/nTof_x17/gamma_flash/sag/intensity')
    ap.add_argument('--tracks', default=f'{WORK}/ntof_pass1/stage3_vt')
    ap.add_argument('--jobs', type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    subs = sorted({tuple(re.search(r'tracks_(run_\d+)_(stat090_\d+)', p).groups())
                   for p in glob.glob(a.tracks + '/tracks_run_*_stat090_*.parquet')})
    print(len(subs), 'sub-runs')
    bad = []
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(one, r, s, out) for r, s in subs]
        for (r, s), fu in zip(subs, futs):
            try:
                res = fu.result()
            except Exception as e:  # noqa
                bad.append((r, s, repr(e))); print('FAIL', r, s, e)
            else:
                print(*res)
    print('failed', len(bad))


if __name__ == '__main__':
    main()
