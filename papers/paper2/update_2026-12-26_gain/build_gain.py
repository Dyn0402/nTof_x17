#!/usr/bin/env python3
"""build_gain.py --runs DIR --out DIR [--jobs 5]: the run-66 resistive-strip voltage scan (chamber E, normal incidence, SPS) with the
present waveform chain.  DIR/run_66/... is a local copy of the EOS decoded files (p2_sps_july/runs/run_66, decoded_root_fa80c06).

For each of the nine voltages:
  1. every event of the final cache builder (rerun/model_audit/sps_build_cache.build_cache: hot and oscillating channels excluded
     per plateau, both views, peak >= 300 ADC, >= 4 strips), re-windowed to the 9 strips around the leading strip -> pickle;
  2. the peak of the leading strip of EVERY trigger of the plateau, per view, for the relative gain (no selection at all).
"""
import argparse, csv, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(REPO, 'rerun', 'model_audit'), os.path.join(REPO, 'rerun', 'model_audit', 'ws_sps'),
                os.path.join(REPO, 'sps_beam_test_26', 'analysis')]
RUN, SUB, DS = 'run_66', 'cfg_gain4.5_peaktime200_opt', 'run66_flat_resist'


def spectrum(sbc, L, bad):
    """Peak of the leading good strip per view for every trigger of plateau L: {'x': array, 'y': array}, one entry per trigger."""
    import glob, uproot, awkward as ak
    D = sbc.datasets.get(DS); lo, hi = next((l + 20., h - 20.) for n, l, h, *_ in D['plateaus'] if n == L)
    files = sorted(glob.glob(os.path.join(sbc.RUNS, RUN, SUB, 'decoded_root_fa80c06', '*_datrun_*_03.root')))
    t0, t1 = sbc.subrun_span(RUN, SUB)
    ts = [uproot.open(f)['nt'].arrays(['timestamp'], library='np')['timestamp'].astype(float) for f in files]
    a, b = ts[0][0], ts[-1][-1]; out = {'x': [], 'y': []}
    for f, s in zip(files, ts):
        w = t0 + (s - a) * (t1 - t0) / (b - a); k = np.flatnonzero((w >= lo) & (w < hi))
        if not len(k):
            continue
        t = uproot.open(f)['nt']
        for e0 in range(k[0], k[-1] + 1, 5000):
            e1 = min(e0 + 5000, k[-1] + 1)
            A = t.arrays(['channel', 'amplitude'], entry_start=e0, entry_stop=e1)
            n = ak.to_numpy(ak.num(A['channel'])); ev = np.repeat(np.arange(e1 - e0), n)
            ch = ak.to_numpy(ak.flatten(A['channel'])).astype(int); am = ak.to_numpy(ak.flatten(A['amplitude'])).astype(float) - sbc.ZS_BASELINE
            for v in 'xy':
                m = (sbc.VIEW[ch] == v) & ~bad[ch]; pk = np.zeros(e1 - e0); np.maximum.at(pk, ev[m], am[m]); out[v].append(pk)
    return {v: np.concatenate(out[v]) for v in 'xy'}


def one(a):
    runs, outd, key, L = a
    import sps_build_cache as sbc
    from zs_scan_job import rewindow
    sbc.RUNS = runs
    ev = sbc.build_cache(RUN, SUB, DS, per_plateau=1_000_000, tan=0.0, only=[L], verbose=False).get(L, {})
    hot = sbc.HOT_LAST.get((RUN, SUB, L), [])
    out = {}
    for k, r in ev.items():
        w = rewindow(r, 32)
        if w is not None:
            w['censor'] = {v: r.get(f'censor_{v}', []) for v in 'xy'}; out[k] = w
    bad = sbc.SEED_BAD.copy(); bad[hot] = True
    for cs in sbc.COUPLE_LAST.get((RUN, SUB, L), {}).values():
        bad[cs] = True
    sp = spectrum(sbc, L, bad)
    pickle.dump(dict(events=out, hot=hot, coupled=sbc.COUPLE_LAST.get((RUN, SUB, L), {}), spectrum=sp),
                open(os.path.join(outd, f'{L}.pkl'), 'wb'), protocol=4)
    return L, len(ev), len(out), len(sp['x']), hot


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=5); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = [r for r in csv.DictReader(open(os.path.join(REPO, 'rerun', 'sps_registry.csv'))) if r['dataset'] == DS]
    with ProcessPoolExecutor(a.jobs) as p:
        for r in p.map(one, [(a.runs, a.out, r['key'], r['plateau']) for r in rows]):
            print(*r, flush=True)
