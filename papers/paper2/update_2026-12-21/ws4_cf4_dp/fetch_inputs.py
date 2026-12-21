#!/usr/bin/env python3
"""fetch_inputs.py [--dest $WORK_DATA/paper2_update/ws4] -- copy the WS4 inputs from EOS over xrootd (desktop, Kerberos),
adler32-verified.  Run with the XRootD bindings (~/.venvs/xrd/bin/python on the desktop).

  pass/<key>/events.parquet, events.meta.json   the pass-1 SPS rows (Analysis_pass1/sps), 13 known-angle rows + run57 d550
  bundle/calib_bundle/                         chamber E's bench bundle the pass used (D_p 0.020, k_w)
  vbox/<key>/vbox.json                         the column durations of the 5 CF4 rows (x17rerun/paper1_spsfigs/vbox)
  runs/run_NN/dream_daq.log                    the sub-run spans (timestamp calibration of sps_build_cache)
  runs/run_NN/<subrun>/decoded_root_fa80c06/*_03.root
      every FEU 03 file of each sub-run that holds events of a known-angle plateau in the pass table (its acq_tag
      column): run_60 overnight_01, 07-14; run_62 driftscan_gap150V; run_63 operating_00 (about 13 GB).  Whole
      sub-runs are copied because the timestamp calibration needs the first and last file of each acquisition.
"""
import argparse
import os

from XRootD import client

EOS = 'root://eospublic.cern.ch/'
P1 = '/eos/experiment/ntof/data/x17/cosmic_bench/Analysis_pass1'
RUNS = '/eos/experiment/ntof/data/x17/p2_sps_july/runs'
VBOX = '/eos/experiment/ntof/data/x17/cosmic_bench/x17rerun/paper1_spsfigs/vbox'
KEYS = ['run60_flush__ov01', 'run60_flush__ov07', 'run60_flush__ov08', 'run60_flush__ov09', 'run60_flush__ov11',
        'run60_flush__ov12', 'run60_flush__ov13', 'run60_flush__ov14', 'run62_rot25_ladder__d600',
        'run62_rot25_ladder__d700', 'run63_rot25__d575', 'run63_rot25__d625', 'run63_rot25__d675', 'run57_rot25_co2__d550']
CF4 = ['run62_rot25_ladder__d600', 'run62_rot25_ladder__d700', 'run63_rot25__d575', 'run63_rot25__d625', 'run63_rot25__d675']
SUBRUNS = ['run_62/driftscan_gap150V', 'run_63/operating_00'] + [f'run_60/overnight_{i:02d}' for i in (1, 7, 8, 9, 10, 11, 12, 13, 14)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', default=os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper2_update', 'ws4'))
    ap.add_argument('--no-raw', action='store_true', help='skip the FEU 03 files')
    a = ap.parse_args()
    jobs = []
    for k in KEYS:
        for f in ('events.parquet', 'events.meta.json'):
            jobs.append((f'{P1}/sps/{k}/{f}', f'{a.dest}/pass/{k}/{f}'))
    for f in ('arrays.npz', 'bundle.json', 'w0kw.json'):
        jobs.append((f'{P1}/mx17_det4_day_6-24-26/long_run/mx17_4/wft/calib_bundle/{f}', f'{a.dest}/bundle/calib_bundle/{f}'))
    for k in CF4:
        jobs.append((f'{VBOX}/{k}/vbox.json', f'{a.dest}/vbox/{k}/vbox.json'))
    for r in ('run_60', 'run_62', 'run_63'):
        jobs.append((f'{RUNS}/{r}/dream_daq.log', f'{a.dest}/runs/{r}/dream_daq.log'))
    if not a.no_raw:
        fs = client.FileSystem(EOS)
        for rs in SUBRUNS:
            d = f'{RUNS}/{rs}/decoded_root_fa80c06'
            st, ls = fs.dirlist(d)
            assert st.ok, (d, st.message)
            jobs += [(f'{d}/{e.name}', f'{a.dest}/runs/{rs}/decoded_root_fa80c06/{e.name}') for e in ls
                     if e.name.endswith('_03.root') and '_datrun_' in e.name]
    cp = client.CopyProcess()
    for src, dst in jobs:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        cp.add_job(EOS + src, dst, force=True, checksummode='end', checksumtype='adler32', parallelchunks=8)
    cp.parallel(8)
    cp.prepare()
    st, res = cp.run()
    bad = [r for r in res if not r['status'].ok]
    print(f'{len(jobs)} files, {len(res) - len(bad)} copied and verified, {len(bad)} failed')
    for r in bad:
        print('  ', r['status'].message)
    raise SystemExit(1 if bad else 0)


if __name__ == '__main__':
    main()
