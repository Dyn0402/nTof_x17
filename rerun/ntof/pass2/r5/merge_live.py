#!/usr/bin/env python3
"""merge_live.py -- stage3_r5 = stage3_r4 with the tracks of chamber D between LO and HI ms taken from the live_cm reconstruction.

    merge_live.py --live STAGE2_LIVE --out OUT [--window-ms 18 30] [--only run_145_stat090_0000] [--jobs 4] [--allow-missing]

STAGE2_LIVE is a local copy of the output of the live_cm pass (same tree as the pass-2 stage 2).  Its candidates inside the window go through the
same steps and the same calibrations as pass 2 (ntof_stage3, vt_view, map_view, censor_join, quality_join, feat, trackcols; kappa, angle map,
charge references, gain and arrival time are not refitted).  An acquisition without live output keeps its pass-2 rows (live_src says so); that is
an error unless it is listed in cal/no_live.txt or --allow-missing is given.  All rows outside the window, and all rows of A, B and C, are copied unchanged from r4.

New columns:
  live_src      1 = row from live_cm, 0 = row from pass 2
  d_shape_ok    D before 30 ms: |ln(q_x/q_y) + 0.07| < 1.2 and at most 60 strips in each view; True everywhere else
  acc_blocked   expected share of tracks that lie on working channels in both views (cal/acc_blocked.csv: chamber, pulse class and time).
                1 after 30 ms and for B; null where it is not known (no time or no intensity, D rows of pass 2 before 30 ms, beam-off).  Divide a RATE
                by it; it is no weight of a single track.
  gated         r4 rule (kept as gated_r4) and d_shape_ok
  ln_gain, q_rel  of live rows: the gain is lowered by 5.4 % (LIVE_LN_GAIN), so that q_rel has no step at the edge of the window
  d_early       D before 26 ms for pass-2 rows (as in r4), before 20 ms for live_cm rows
"""
import warnings; warnings.filterwarnings("ignore")
import argparse, csv, glob, hashlib, json, os, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; NT = HERE.parents[1]; REPO = NT.parents[1]
sys.path[:0] = [str(REPO), str(NT), str(NT / 'stage3'), str(HERE.parent / 'r4')]
WD = Path(os.environ.get('WORK_DATA', '/media/ucla/work')); P1, P2 = WD / 'ntof_pass1', WD / 'ntof_pass2'
os.environ.setdefault('X17_TRIGTIME_DIR', str(P1 / 'context_r2/trigtime')); os.environ.setdefault('X17_KAPPA_FILE', str(P2 / 'kappa/d239/vt_kappa.json'))
CANON = NT / 'ledger_canon_pass2.json'
#: medians of chi2/dof of the live winners in 37 full live_cm tables (runs 145 and 104).  The window alone has another median.
CHI2_MEDIAN = {'x': 2.92, 'y': 3.63}
CUT_LNB0, CUT_LNB, CUT_NSTRIP, CUT_BEFORE_MS, D_EARLY_LIVE_MS = 0.07, 1.2, 60, 30.0, 20.0
#: ln(q_rel) of live_cm minus pass 2 for the same D tracks after 30 ms, 37 acquisitions: even -0.054 +- 0.009, odd -0.054 +- 0.010.  Taken out of ln_gain and
#: q_rel of live rows, because the gain table was made from pass-2 tracks.  The charges themselves are not changed.
LIVE_LN_GAIN = -0.054
KEY = ['tag', 'event_id', 'arm', 'track_id']


def acceptance(arm, ms, intensity, live, cal=None):
    """expected share of tracks on working channels, see the column acc_blocked"""
    a = pd.read_csv(cal or HERE / 'cal/acc_blocked.csv'); out = np.full(len(arm), np.nan); out[arm == 'B'] = 1.0
    for A in 'ACD':
        for c, m in (('ded', intensity >= 600), ('par', intensity < 600)):
            q = a[(a.arm == A) & (a.cls == c)].dropna(subset=['acc']).sort_values('ms'); m = m & (arm == A) & np.isfinite(ms)
            if not m.any() or not len(q): continue
            v = np.interp(ms[m], q.ms, q.acc, left=np.nan); v[ms[m] >= 30] = 1.0; out[m] = v
    out[(arm == 'D') & ~live & ~(ms >= 30)] = np.nan
    return out.astype('f4')


def shape_ok(d):
    ms = d.t_since_flash_ns.to_numpy(float) / 1e6
    with np.errstate(all='ignore'):
        ok = (np.abs(np.log(d.x_q_sum.to_numpy(float) / d.y_q_sum.to_numpy(float)) + CUT_LNB0) < CUT_LNB) & (np.fmax(d.x_n_strips.to_numpy(float), d.y_n_strips.to_numpy(float)) <= CUT_NSTRIP)
    return ok | (d.arm.to_numpy() != 'D') | ~(ms < CUT_BEFORE_MS)


def live_rows(stem, live, window, tmp, medians):
    """(D rows of the live_cm output inside the window in the r4 schema, tags with output)"""
    import ntof_ledger as L, ntof_stage3 as S3, vt_view, map_view, censor_join, quality_join
    from sept26_prelim_analysis import build_tracks as BT
    import build as R4, feat, trackcols as TC
    run, sub = stem.split('_')[2], '_'.join(stem.split('_')[3:]); canon = L.load_canon(str(CANON))
    rows = [r for r in csv.DictReader(open(NT / 'ntof_registry.csv')) if r['excluded'] != 'True' and (r['run'], r['subrun']) == (run, sub)]
    key = f'run_{run}_{sub}'; tt = pd.read_parquet(tmp / f'../times/{key}.parquet').set_index('event_id').t_since_flash_ns / 1e6
    roots = {'stage2': str(live)}; S = {k: str(tmp / 's2' ) for k in ('stage2', 'side', 'tests', 'rerun_dbeam_L1')}; S['pass1_stage2'] = str(tmp / 'none')
    tags = []; n = 0; full = dict(pass1_stage2='/none', side='/none', tests='/none', rerun_dbeam_L1='/none', **roots)
    for r in rows:
        d, s = S3.canonical(r, 'D', canon, full); f = Path(d) / f'{s}.candidates.parquet'
        if not f.exists(): continue
        c = pd.read_parquet(f); t = tt.reindex(c.event_id).to_numpy(); c = c[(t >= window[0]) & (t < window[1])]; tags.append(r['tag'])
        o = Path(S3.canonical(r, 'D', canon, S)[0]); o.mkdir(parents=True, exist_ok=True); c.to_parquet(o / f.name, index=False); n += len(c)
        (o / f'{s}.meta.json').write_text((Path(d) / f'{s}.meta.json').read_text())
    if not n: return None, tags
    BT._late_quality_medians = lambda *a: dict(medians)
    for k in ('s3', 'vt', 'map', 'none'): (tmp / k).mkdir()
    vt = P1 / 'vt/vt_smooth.parquet'
    x = S3.one(run, sub, rows, canon, S, str(tmp / 's3'), True, str(vt), hashlib.md5(vt.read_bytes()).hexdigest(), str(P1 / 'context_r2/stage1'), True)
    if x[3]: raise RuntimeError(x[3])
    vt_view.one(tmp / 's3' / f'{stem}.parquet', tmp / 'vt', True)
    mp = P2 / 'd239/map/angle_map.json'; map_view.one(tmp / 'vt' / f'{stem}.parquet', tmp / 'map', json.load(open(mp)), str(mp), hashlib.md5(mp.read_bytes()).hexdigest(), True)
    v = tmp / 'map' / f'{stem}.parquet'; censor_join.one(v, rows, canon, S, True)
    quality_join.one(v, rows, canon, json.loads((P2 / 'd239/final/quality_refs.json').read_text()), 'none', True)   # low_charge is a cut of A and C
    old = os.getcwd(); os.chdir(tmp)
    try:
        os.symlink(P2 / 'triggers', 'triggers'); feat.S2 = str(tmp / 's2'); feat.one(f'run_{run}', sub)
        add_b = TC.add_b; TC.add_b = lambda d, r, s, beam, info: add_b(d, r, s, False, info)                          # no rows of B here
        R4.SRC, R4.OUT = str(tmp / 'map') + '/', str(tmp / 'r4') + '/'; R4.one(stem); TC.add_b = add_b
    finally: os.chdir(old)
    return pd.read_parquet(tmp / 'r4' / f'{stem}.parquet'), tags


def one(stem, a):
    dst = Path(a.out) / f'{stem}.parquet'
    if dst.exists() and not a.force: return f'{stem}: exists'
    from trigger_times import table
    src = Path(a.r4) / f'{stem}.parquet'; r4 = pd.read_parquet(src); lo, hi = a.window_ms; m0 = r4.arm.astype(str).to_numpy()
    beam = (P2 / f"triggers/triggers_{stem[len('tracks_'):]}.parquet").exists(); new, tags = None, []
    if beam:
        with tempfile.TemporaryDirectory(dir=a.tmp) as td:
            td = Path(td); (td / 'times').mkdir(); (td / 'w').mkdir(); k = stem[len('tracks_'):]; table(k).to_parquet(td / 'times' / f'{k}.parquet')
            new, tags = live_rows(stem, Path(a.live), (lo, hi), td / 'w', dict(x=a.chi2_median[0], y=a.chi2_median[1]))
        none = {tuple(q.split()) for q in open(HERE / 'cal/no_live.txt') if q[0] != '#'}
        missing = sorted(t for t in set(json.load(open(src.with_suffix('.meta.json')))['rows']) - set(tags) if (k, t) not in none)
        if missing and not a.allow_missing: raise FileNotFoundError(f'{stem}: no live_cm output for {missing}')
    ms = r4.t_since_flash_ns.to_numpy(float) / 1e6; drop = (m0 == 'D') & (ms >= lo) & (ms < hi) & r4.tag.astype(str).isin(tags).to_numpy()
    keep = r4[~drop].copy(); keep['live_src'] = np.int8(0); parts = [keep[keep.arm.astype(str) != 'D'], keep[keep.arm.astype(str) == 'D']]
    if new is not None:
        assert list(new.columns) == list(r4.columns), set(new.columns) ^ set(r4.columns)
        t = new.t_since_flash_ns.to_numpy(float) / 1e6; assert ((t >= lo) & (t < hi)).all() and (new.arm == 'D').all()
        # r4 stores a flag as int64 or bool where every trigger has n_TOF flags; a live track in a trigger without them needs the nullable type, as in the other sub-runs
        null = {'int64': 'Int64', 'bool': 'boolean'}
        kind = {c: null.get(str(r4[c].dtype), r4[c].dtype) if new[c].isna().any() else r4[c].dtype for c in r4.columns}
        for q in parts:
            for c, k in kind.items():
                if q[c].dtype != k: q[c] = q[c].astype(k)
        new = new.astype(kind); new['live_src'] = np.int8(1); new['ln_gain'] += np.float32(a.live_ln_gain); new['q_rel'] /= np.float32(np.exp(a.live_ln_gain)); parts.append(new)
    d = pd.concat(parts[1:]).sort_values(['tag', 'event_id', 'track_id'], kind='stable'); d = pd.concat([parts[0], d], ignore_index=True)
    assert not d.duplicated(KEY).any() and len(d) == len(r4) - drop.sum() + (0 if new is None else len(new))
    live = (d.live_src == 1).to_numpy(); arm = d.arm.astype(str).to_numpy(); ms = d.t_since_flash_ns.to_numpy(float) / 1e6
    d['d_shape_ok'] = shape_ok(d) if beam else True
    d['acc_blocked'] = acceptance(arm, ms, d.intensity_e10.to_numpy(float), live) if beam else np.float32('nan')
    d['gated_r4'] = d.gated.astype(bool); d['gated'] = d.gated_r4 & d.d_shape_ok
    d['d_early'] = np.where(live, ~(ms >= D_EARLY_LIVE_MS), d.d_early.to_numpy(bool))
    os.makedirs(a.out, exist_ok=True); d.to_parquet(str(dst) + '.tmp', index=False, compression='zstd'); os.replace(str(dst) + '.tmp', dst)
    m = json.load(open(src.with_suffix('.meta.json')))
    m['r5'] = dict(built=time.strftime('%Y-%m-%dT%H:%M:%S'), window_ms=[lo, hi], live_stage2=str(a.live), r4=str(src.resolve()), tags_live=tags, chi2_median=a.chi2_median, live_ln_gain=a.live_ln_gain,
                   rows_r4=len(r4), rows_replaced=int(drop.sum()), rows_live=int(live.sum()), gated_replaced=int(r4.gated[drop].sum()), gated_live=int(d.gated[live].sum()),
                   gated_lost_shape_cut_pass2_rows=int((d.gated_r4 & ~d.gated & ~live).sum()), code_live=a.live_code)
    json.dump(m, open(dst.with_suffix('.meta.json'), 'w')); q = m['r5']
    return f"{stem}: {len(tags)} live acquisitions, D rows in the window {q['rows_replaced']} -> {q['rows_live']}, gated {q['gated_replaced']} -> {q['gated_live']}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--live', required=True); p.add_argument('--out', required=True); p.add_argument('--r4', default=str(P2 / 'stage3_r4')); p.add_argument('--window-ms', type=float, nargs=2, default=(18., 30.))
    p.add_argument('--only', default=None, help='comma list of run_<r>_<sub>'); p.add_argument('--jobs', type=int, default=4); p.add_argument('--allow-missing', action='store_true'); p.add_argument('--force', action='store_true')
    p.add_argument('--tmp', default=None); p.add_argument('--chi2-median', type=float, nargs=2, default=(CHI2_MEDIAN['x'], CHI2_MEDIAN['y'])); p.add_argument('--live-code', default=''); p.add_argument('--live-ln-gain', type=float, default=LIVE_LN_GAIN)
    a = p.parse_args(); a.live = os.path.abspath(a.live); a.out = os.path.abspath(a.out)
    if os.path.realpath(a.out) == os.path.realpath(a.r4): raise SystemExit('--out must not be the r4 directory')
    L = [f'tracks_{s}' for s in a.only.split(',')] if a.only else sorted(os.path.basename(f)[:-8] for f in glob.glob(a.r4 + '/tracks_run_*.parquet')); bad = 0
    with ProcessPoolExecutor(a.jobs, max_tasks_per_child=1) as ex:
        for s, f in [(s, ex.submit(one, s, a)) for s in L]:
            try: print(f.result(), flush=True)
            except Exception as e: bad += 1; print(f'{s}: FAILED {type(e).__name__}: {e}', flush=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__': main()
