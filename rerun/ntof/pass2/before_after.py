#!/usr/bin/env python3
"""before_after.py -- headline numbers of the n_TOF downstream on three runs of the same code (audit plan step 5 gate).

    base  pass 1, r3 map, quality flags q600 + B box, chambers at 234.6 mm   ($WORK_DATA/ntof_pass1/ana_base)
    w30   pass 2 tables (built at 239.6 mm) read with the 234.6 mm geometry ($WORK_DATA/ntof_pass2/ana_w30; a mistake, kept
          because it shows which numbers depend on the distance alone)
    pass2 pass 2, r3 map, flags r28 + B box, chambers at 239.6 mm           ($WORK_DATA/ntof_pass2/ana)

One row per (study, quantity) with the value in each and an error where the study gives one.  Writes
results/before_after.csv next to this file's distance/ folder.

    before_after.py [--base DIR] [--w30 DIR] [--pass2 DIR]
"""
import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WD = Path('/media/ucla/work')
RUNS = {'base': (WD / 'ntof_pass1/ana_base', 'pass1base'), 'w30': (WD / 'ntof_pass2/ana_w30', 'pass2'),
        'pass2': (WD / 'ntof_pass2/ana', 'pass2')}


def rows_imaging(d, _):
    t = pd.read_csv(d / 'imaging_campaign/per_arm.csv')
    for _, r in t.iterrows():
        yield 'capsule imaging (band crossing, per run)', f'{r.arm} {r.axis} median [mm]', r.median_mm, r.std_mm / math.sqrt(r.n_runs)


def rows_pose(d, _):
    t = pd.read_csv(d / 'capsule_pose/data.csv')
    for _, r in t[t.window.isin(['late', 'mid', 'beam_bgsub'])].iterrows():
        yield 'capsule pose, data side', f'{r.arm} {r.window} tracks', r.n, None
        yield 'capsule pose, data side', f'{r.arm} {r.window} x crossing [mm]', r.x_cross, r.x_err
        yield 'capsule pose, data side', f'{r.arm} {r.window} y crossing [mm]', r.y_cross, r.y_err
        yield 'capsule pose, data side', f'{r.arm} {r.window} in-focus fraction', r.f_focus, None


def rows_focus(_, label):
    f = REPO / f'ntof_cosmics/results/focus_split/focus_split_{label}.csv'
    if not f.exists():
        return
    t = pd.read_csv(f)
    key = [c for c in t.columns if t[c].dtype == object]
    for _, r in t.iterrows():
        name = ' '.join(str(r[c]) for c in key if str(r[c]) != label)
        if 'all' not in name and '20' not in name:
            continue
        for c in t.columns:
            if c in key or not c.startswith('s'):
                continue
            yield 'capsule focus scale (split)', f'{name} {c}', r[c], None


def rows_tof(d, _):
    t = pd.read_csv(d / 'capsule_tof/tof.csv')
    t = t[t.chain == 'pass1']
    for _, r in t[t.lo.isin([4.0, 8.0, 12.0, 20.0, 40.0])].iterrows():
        yield 'tracks in time (capsule_tof)', f'{r.arm} {r.lo:g}-{r.hi:g} ms tracks per ms', r.per_ms, None
        yield 'tracks in time (capsule_tof)', f'{r.arm} {r.lo:g}-{r.hi:g} ms pointing excess', r.excess, None


def rows_same(d, _):
    for arm in 'AC':
        for kind in ('same_chamber', 'same_chamber_late'):
            m = d / kind / f'pass1_{arm}' / 'det_a_intra.meta.json'
            if m.exists():
                j = json.load(open(m))
                yield 'same-chamber pairs', f'{arm} {kind.replace("same_chamber", "all ToF").replace("all ToF_late", ">= 12 ms")} pairs', j['n_pairs'], None
        v = d / 'same_chamber_late' / f'pass1_{arm}' / 'vertex_excess.csv'
        if v.exists():
            t = pd.read_csv(v)
            r = t.iloc[0]
            for c in t.columns:
                if any(k in c for k in ('ratio', 'excess')) and t[c].dtype != object:
                    yield 'same-chamber pairs', f'{arm} >= 12 ms {c} ({" ".join(str(r[k]) for k in t.columns if t[k].dtype == object)})', r[c], None
    if not (d / 'same_chamber_late/pass1_A/pairs.parquet').exists():      # w30 has no late pairs; its all-time excess is an artefact
        return
    t = pd.read_csv(d / 'same_chamber/physics_compare.csv')
    for _, r in t[(t.chain == 'pass1') & (t.model == 'independent')].iterrows():
        x = pd.read_csv(d / 'same_chamber/physics_excess_spectrum.csv')
        e = x[(x.chain == 'pass1') & (x.arm == r.arm)].err
        yield 'same-chamber pairs', f'{r.arm} >= 12 ms vertex excess, summed over angle bins', r.excess, math.sqrt((e ** 2).sum())


def rows_scint(d, _):
    log = (d / 'logs/scint_ana.log').read_text()
    for arm, block in re.findall(r'^([ACD]): .*?\n(.*?)done', log, re.S | re.M):
        m = re.search(r'pass 2 alpha (\S+) lam (\S+) lam_v (\S+); offsets wall (\S+) plas (\S+)', block)
        if m:
            for k, v in zip(('alpha', 'lambda', 'lambda_v', 'wall offset [mm]', 'plastic offset [mm]'), m.groups()):
                yield 'scintillator stack', f'{arm} {k}', float(v.rstrip(';')), None


def rows_chb(d, _):
    t = pd.read_csv(d / 'chamber_b/chamber_b_run_145.csv')
    for _, r in t.iterrows():
        yield 'wall match, run_145 (chamber_b)', f'{r.arm} tracks', r.n, None
        yield 'wall match, run_145 (chamber_b)', f'{r.arm} u-segment match', r.u_match, None
        yield 'wall match, run_145 (chamber_b)', f'{r.arm} along-bar correlation v', r.v_corr, None


def rows_tight(d, _):
    j = json.load(open(d / 'tight_coincidence/tight_coincidence_campaign.meta.json'))
    for k in ('n_tagged', 'n_tight', 'n_b2b_tagged', 'n_tight_pair'):
        yield 'two-arm tight coincidences (run_145)', k, j[k], None


def rows_pv(d, _):
    t = pd.read_csv(d / 'pair_vertex/image_fit.csv')
    for _, r in t[(t.cut_mm == 60.0)].iterrows():
        yield 'pair-vertex image', f'{r.selection} {r.coord} ({r.chamber}) pairs', r.n_data, None
        yield 'pair-vertex image', f'{r.selection} {r.coord} ({r.chamber}) band excess', r.band_excess, None
        if r.centre_free:
            yield 'pair-vertex image', f'{r.selection} {r.coord} ({r.chamber}) centre [mm]', r.c, r.c_err
    s = d / 'pair_vertex/intra_summary.csv'
    if s.exists():
        t = pd.read_csv(s)
        for _, r in t[t.kind == 'real'].iterrows():
            yield 'pair-vertex image', f'{r.arm} same-chamber pairs', r.n_pairs, None


def rows_res(_, label):
    f = REPO / f'rerun/ntof/stage3/resolution/resolution_{label}.csv'
    t = pd.read_csv(f)
    for _, r in t[t.lo.isin([0.0, 0.12, 0.3])].iterrows():
        yield 'single-track resolution (run_149 A-C lines)', f'{r.arm} {r.axis} |tan| {r.lo:g}-{r.hi:g} sigma [mrad]', 1e3 * r.sigma, None
        yield 'single-track resolution (run_149 A-C lines)', f'{r.arm} {r.axis} |tan| {r.lo:g}-{r.hi:g} lines', r.n, None


def rows_calo(d, _):
    f = d / 'calorimetry/mip_beam.parquet'
    if f.exists():
        t = pd.read_parquet(f)
        yield 'calorimetry beam through-goers', 'tracks', len(t), None


STUDIES = [rows_imaging, rows_pose, rows_focus, rows_tof, rows_same, rows_scint, rows_chb, rows_tight, rows_pv, rows_res,
           rows_calo]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, (p, _) in RUNS.items():
        ap.add_argument(f'--{k}', default=str(p))
    ap.add_argument('--out', default=str(HERE / 'distance/results/before_after.csv'))
    a = ap.parse_args()
    out = {}
    for k, (_, label) in RUNS.items():
        d = Path(getattr(a, k))
        lab = 'pass1base' if k == 'base' else ('pass2' if k == 'pass2' else 'pass2_w30')
        for fn in STUDIES:
            try:
                for study, q, v, e in fn(d, lab):
                    out.setdefault((study, q), {})[k] = float(v)
                    if e is not None and k == 'pass2':
                        out[(study, q)]['err'] = float(e)
            except FileNotFoundError as ex:
                print(f'{k} {fn.__name__}: {ex}')
    T = pd.DataFrame([dict(study=s, quantity=q, **v) for (s, q), v in out.items()])
    for c in ('base', 'w30', 'pass2', 'err'):
        if c not in T:
            T[c] = float('nan')
    if Path(a.out).exists():       # ana_w30 was a one-off run, since deleted: keep its stored numbers
        old = pd.read_csv(a.out).set_index(['study', 'quantity']).w30
        T['w30'] = T.w30.fillna(pd.Series([old.get(k, float('nan')) for k in zip(T.study, T.quantity)], T.index))
    T['change'] = T.pass2 - T.base
    T['rel'] = T.change / T.base.abs()
    T['n_err'] = T.change.abs() / T.err
    T[['study', 'quantity', 'base', 'w30', 'pass2', 'err', 'change', 'rel', 'n_err']].to_csv(a.out, index=False)
    pd.set_option('display.width', 250, 'display.max_rows', 500, 'display.max_colwidth', 70)
    print(T[['study', 'quantity', 'base', 'w30', 'pass2', 'err', 'rel', 'n_err']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
