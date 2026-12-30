#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pass1_tracks.py -- where downstream analysis finds the n_TOF pass-1 products, and one reader.

The n_TOF pass 1 (`rerun/ntof/NTOF_PASS_PLAN_2026-11-02.md`, final 2026-11-20) replaces
``stage3_fullpass``, ``stage3_is2_v2``, ``stage3_is2_v2_cf`` and ``reco_fullpass`` /
``fullpass_is2_v2``.  Three local directories, all under ``$WORK_DATA/ntof_pass1/`` (desktop ucla;
``~/work_data/ntof_pass1/`` on the laptop; ``$X17_PASS1`` overrides the base):

``stage3/``     the pass's stage 3 as on EOS ``Analysis_pass1/stage3/`` (MD5SUMS): one table per
                sub-run (543), all four arms, frozen-v columns + ``<col>_vt`` twins.
``stage3_vt/``  **the analysis view** (``rerun/ntof/stage3/vt_view.py``): the same tables with the
                v(t) angles under the plain names (``tanx`` = stage-3 ``tanx_vt``, ``gated`` =
                ``gated_vt``, ...) and the frozen ones as ``<col>_frozen``.  This is what a script
                of the is2_v2 era reads: same file names (``tracks_run_<r>_<sub>.parquet``), same
                columns.  Decision (Dylan 2026-11-17): v(t) table correction, acceptance true
                |tan| < 0.5 (``gated`` already includes it).  There is no k: ``k_arm`` is 1,
                and ``tan_raw_x/y`` hold the v(t) angle too (frozen as ``tan_raw_*_frozen``).
                B has no angle (positions only: its angles are null, gated = gated_reco).
``reco_tree/``  the canonical stage-2 outputs merged per (sub-run, arm) in the old layout
                ``run_<r>/<sub>/mx17_<arm>/events_prelim.parquet`` (``rerun/ntof/stage3/reco_tree.py``).

Both derived directories are regenerable from EOS; neither is archived.

``stage3_r4/``  the analysis view of 2026-12-26 (``rerun/ntof/pass2/r4/``): every column of ``stage3_vt`` plus the
                rebuilt coincidence flags, ``hv_ok`` (in ``gated``), gain-corrected charge, arrival time, point-like
                flag and more (docs/PARAMETERS.md).
``stage3_r5/``  **the analysis view of pass 2 since 2026-12-27** (``rerun/ntof/pass2/r5/``): stage3_r4 with the tracks of
                chamber D between 18 and 30 ms from the ``live_cm`` reconstruction, plus ``live_src``, ``d_shape_ok`` (in
                ``gated``), ``acc_blocked``.  EOS ``Analysis_pass2/stage3_r5``.  ``$X17_PASS1_VIEW`` (a directory name
                or a full path) selects another view, e.g. ``stage3_vt`` for the tables before 2026-12-26.
``triggers/``   every trigger DREAM recorded, with and without a Micromegas hit (``read_triggers``); use
                ``denominators`` for rates per trigger, per pulse or per proton.  ``$X17_TRIGGERS`` overrides.

    from sept26_prelim_analysis import pass1_tracks as p1
    d = p1.read(['run', 'arm', 'event_id', 'gated', 'tanx', 'tany'], arms=('A', 'C'))

    python -m sept26_prelim_analysis.pass1_tracks          # where everything resolves
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

EOS_PASS1 = '/eos/experiment/ntof/data/x17/july_beam/Analysis_pass1'
#: the n_TOF pass the analysis reads.  Since 2026-12-20 pass 2 (Dylan: chambers at 239.6 / 239.1 mm, stage 3 + the r3 spline
#: map + quality flags, EOS Analysis_pass2/stage3; rerun/ntof/pass2/distance/report.html).  The module keeps its name, and the
#: chain label 'pass1' in the downstream scripts means 'the current n_TOF pass through this module'.  $X17_PASS (a directory
#: name under $WORK_DATA) or $X17_PASS1 (a full path) select another; X17_PASS=ntof_pass1 is the previous pass.
PASS = os.environ.get('X17_PASS', 'ntof_pass2')
EOS_PASS = {'ntof_pass1': EOS_PASS1, 'ntof_pass2': EOS_PASS1.replace('pass1', 'pass2')}.get(PASS, EOS_PASS1)
EOS_STAGE3 = EOS_PASS + '/stage3'
#: the analysis acceptance on the v(t) angle (vt_join.TAN_MAX_VT); `gated` in the view applies it
TAN_MAX_VT = 0.5
CHAIN = 'pass1'
#: the measured capsule source in the global frame [mm] (x from the A/C late band crossings on the analysis view, z from
#: D: -4.5 +- 1, tracking audit 2026-11-22 findings 16 and 19).  Scans that measure a miss distance (focus scale,
#: pointing fractions) take it about THIS point, not about the nominal axis (0, 0): about the axis the tan-sign split
#: of the focus scale was 0.86 / 1.14 on A, and re-centred 1.00 / 1.00 (imaging review 4).  Update when the source
#: estimate changes; $X17_SOURCE_XZ="x,z" overrides.
SOURCE_XZ_MM = tuple(float(v) for v in os.environ.get('X17_SOURCE_XZ', '-10.9,-4.5').split(','))
#: runs before the 27 July access: chamber A x connector 8 dead (CLAUDE.md)
PRE_ACCESS_RUNS = ('run_79', 'run_81')


#: the analysis view of each pass (any other pass: stage3_vt)
VIEW_OF_PASS = {'ntof_pass2': 'stage3_r5'}


def base() -> Path:
    env = os.environ.get('X17_PASS1')
    cands = [Path(env).expanduser()] if env else []
    wd = os.environ.get('WORK_DATA')
    if wd:
        cands.append(Path(wd) / PASS)
    cands += [Path('/media/ucla/work') / PASS, Path.home() / 'work_data' / PASS]
    for p in cands:
        if (p / 'stage3').is_dir():
            return p
    raise FileNotFoundError(f'n_TOF {PASS} products not found; tried ' + ', '.join(map(str, cands)) +
                            f'; set $X17_PASS1, or fetch stage3/ from {EOS_STAGE3}')


def _need(name: str, how: str) -> Path:
    p = base() / name
    if not p.is_dir():
        raise FileNotFoundError(f'{p} missing: build it with {how}')
    return p


def stage3_dir(view: str = 'vt') -> Path:
    """``view='vt'`` the analysis view (default), ``'raw'`` the stage 3 as on EOS."""
    if view == 'raw':
        return check_distance(_need('stage3', f'a copy of {EOS_STAGE3}'))
    default = VIEW_OF_PASS.get(base().resolve().name, 'stage3_vt')
    name = os.environ.get('X17_PASS1_VIEW', default)
    how = f'a copy of {EOS_PASS}/stage3_r5' if name == 'stage3_r5' else 'rerun/ntof/stage3/vt_view.py (+ map_view.py)'
    return check_distance(_need(name, how))


_CHECKED = set()


def check_distance(d: Path) -> Path:
    """Refuse tables built at another chamber distance than the geometry this process uses (ntof_tracking.reco.geometry
    W_STRIP, $X17_W_STRIP): positions, pointing and every extrapolation would be off by the difference (5 mm between pass 1
    and pass 2).  Sidecars without the field were built at 30.1 mm."""
    if d in _CHECKED:
        return d
    import json
    from ntof_tracking.reco import geometry as G
    m = next(iter(sorted(d.glob('tracks_run_*.meta.json'))), None)
    if m is not None:
        w = float(json.load(open(m)).get('geometry', {}).get('w_strip_mm', G.W_STRIP_PASS1))
        if abs(w - G.W_STRIP) > 1e-6:
            raise RuntimeError(f'{d}: tables built with W_STRIP = {w} mm, the geometry uses {G.W_STRIP} mm '
                               f'(set X17_W_STRIP={w} for these tables)')
    _CHECKED.add(d)
    return d


def ana_dir() -> Path:
    """The pass-1 downstream output root: ``$X17_PASS1_ANA`` if set (a side-by-side rerun, e.g. on another view),
    else ``<base>/ana``."""
    env = os.environ.get('X17_PASS1_ANA')
    return Path(env) if env else base() / 'ana'


def reco_dir() -> Path:
    return _need('reco_tree', 'rerun/ntof/stage3/reco_tree.py')


def files(runs: Iterable | None = None, view: str = 'vt') -> list[Path]:
    """Sub-run tables, sorted; ``runs`` as ints or 'run_145' strings."""
    fs = sorted(stage3_dir(view).glob('tracks_run_*_*.parquet'))
    if runs is not None:
        want = {r if str(r).startswith('run_') else f'run_{int(r)}' for r in runs}
        fs = [f for f in fs if '_'.join(f.stem.split('_')[1:3]) in want]
    return fs


_SCHEMA = {}


def campaign_schema(view: str = 'vt'):
    """One schema over every sub-run table: beam-off sub-runs lack the flash columns, which read as null."""
    if view not in _SCHEMA:
        import pyarrow as pa
        import pyarrow.parquet as pq
        _SCHEMA[view] = pa.unify_schemas([pq.read_schema(f).remove_metadata() for f in files(None, view)],
                                         promote_options='permissive')
    return _SCHEMA[view]


def read(columns: Sequence[str], *, view: str = 'vt', arms: Iterable[str] | None = None,
         runs: Iterable | None = None, filter=None) -> pd.DataFrame:
    """Read ``columns`` over the campaign (or ``runs``), optionally for ``arms`` only.

    ``filter`` is an extra ``pyarrow.dataset`` expression.
    """
    import pyarrow.dataset as ds
    fs = files(runs, view)
    if not fs:
        raise FileNotFoundError(f'no pass-1 stage-3 tables for runs={runs}')
    dset = ds.dataset([str(f) for f in fs], format='parquet', schema=campaign_schema(view))
    flt = filter
    if arms is not None:
        e = ds.field('arm').isin(list(arms))
        flt = e if flt is None else (flt & e)
    return dset.to_table(columns=list(columns), filter=flt).to_pandas()


def cosmic_tags() -> list[str]:
    """Acquisition tags of the beam-off (cosmic) sub-runs, from the run registry (rclass ``cosmic``, not excluded).

    Select beam-off events with this, never with ``t_since_flash_ns`` null: until the slim fix (tracking audit
    2026-11-22, finding 12) 14.7 % of production tracks had no time since flash, and a null time put 14,742 beam
    events into the 46,171 "cosmic" A-C lines.  Tags are unique over the campaign (date + time stamps)."""
    import csv
    reg = Path(__file__).resolve().parents[1] / 'rerun' / 'ntof' / 'ntof_registry.csv'
    return sorted(r['tag'] for r in csv.DictReader(open(reg)) if r['rclass'] == 'cosmic' and r['excluded'] != 'True')


def cosmic_filter():
    """``pyarrow.dataset`` expression for the beam-off rows (``cosmic_tags``), for ``read(filter=...)``."""
    import pyarrow.dataset as ds
    return ds.field('tag').isin(cosmic_tags())


def nomap(d: pd.DataFrame) -> pd.DataFrame:
    """Replace every column that has a ``<col>_nomap`` twin by that twin (the v(t) value before the angle map).

    The angle map is FITTED on cosmic lines (line_residuals, bd_map, angle_map fit), so those must be built on the
    unmapped slopes; reading the mapped analysis view would fit a residual map that map_view then applies to unmapped
    input.  ``gated`` becomes ``gated_nomap`` (|tan| < 0.5 on the unmapped angle) AND NOT ``censored_window`` when
    that column was read: the censored-window cut is not an angle cut and stays.  A table without the twins (an
    unmapped view) is returned unchanged."""
    tw = [c[:-6] for c in d.columns if c.endswith('_nomap') and c[:-6] in d.columns]
    if not tw:
        return d
    keep_b = d['gated'].fillna(False).astype(bool) if 'gated' in tw and {'arm', 'b_quality'} <= set(d.columns) else None
    d = d.drop(columns=tw).rename(columns={c + '_nomap': c for c in tw})
    if 'gated' in tw and 'censored_window' in d.columns:
        d['gated'] = d['gated'].fillna(False).astype(bool) & ~d['censored_window'].fillna(False).astype(bool)
    if keep_b is not None:                                # stage3_r4: the gate of B does not contain the angle map
        d['gated'] = d['gated'].fillna(False).astype(bool).where(d['arm'].astype(str) != 'B', keep_b)
    if 'gated' in tw and 'hv_ok' in d.columns:            # stage3_r4: the voltage exclusion is not an angle cut either
        d['gated'] = d['gated'].fillna(False).astype(bool) & d['hv_ok']
    if 'gated' in tw and 'd_shape_ok' in d.columns:       # stage3_r5: nor is the shape cut of D before 30 ms
        d['gated'] = d['gated'].fillna(False).astype(bool) & d['d_shape_ok']
    return d


R4_CAL = Path(os.environ.get('X17_R4_CAL', Path(__file__).resolve().parents[1] / 'rerun/ntof/pass2/r4/cal'))
R5_CAL = Path(__file__).resolve().parents[1] / 'rerun/ntof/pass2/r5/cal'


def hv_ok(t_wall, arm: str):
    """True where the drift and resistive voltages of ``arm`` were nominal at wall-clock time ``t_wall`` (the column of the
    trigger list and of stage3_r4: seconds, local time read as UTC).  One list for every analysis: cal/hv_exclude.csv, from the
    HV log of all 543 sub-runs.  In production the only loss is A, 2026-08-10 05:52:38-06:02:13.  B's drift channel is not in it."""
    import numpy as np
    h = pd.read_csv(R4_CAL / 'hv_exclude.csv', parse_dates=['start', 'stop'])
    h = h[h.arm == arm]
    t = np.asarray(t_wall, float)
    ok = np.ones(t.shape, bool)
    for a, b in zip(h.start, h.stop):
        with np.errstate(invalid='ignore'):
            ok &= ~((t >= a.timestamp()) & (t <= b.timestamp()))
    return ok


#: arm shares of the triggers without a Micromegas hit, from the raw n_TOF pulses (ref_tables 2026-12-26, 13 sub-runs)
NO_HIT_ARM = dict(A=0.193, B=0.394, C=0.221, D=0.192)


def triggers_dir() -> Path:
    env = os.environ.get('X17_TRIGGERS')
    return Path(env) if env else _need('triggers', 'rerun/ntof/pass2/r4/trg.py')


def read_triggers(columns: Sequence[str] | None = None, runs: Iterable | None = None, filter=None) -> pd.DataFrame:
    """The full trigger list (25,567,702 rows; 291,328 with ``no_mm_hit``).  One row per recorded trigger of the 293 production
    sub-runs; the flash trigger of each burst has ``is_flash``; ``in_bunch`` = the burst has an n_TOF bunch."""
    import pyarrow.dataset as ds
    fs = sorted(triggers_dir().glob('triggers_run_*.parquet'))
    if runs is not None:
        want = {r if str(r).startswith('run_') else f'run_{int(r)}' for r in runs}
        fs = [f for f in fs if '_'.join(f.stem.split('_')[1:3]) in want]
    return ds.dataset([str(f) for f in fs], format='parquet').to_table(
        columns=list(columns) if columns is not None else None, filter=filter).to_pandas()


def b_usable(ntof_run, bunch):
    """True for the pulses in which chamber B's cathode was charged (class I-III), the only ones with ``gated`` B tracks in
    stage3_r4.  Table: ``cal/b_pulses.parquet``, from role bdrift ($X17_B_BUNCHES)."""
    import numpy as np
    p = os.environ.get('X17_B_BUNCHES') or R4_CAL / 'b_pulses.parquet'
    q = pd.read_parquet(p, columns=['run', 'subrun', 'ntof_run', 'bunch', 'quality'])
    q = q[q.quality.astype(str).isin(['I', 'II', 'III'])]
    bad = pd.read_csv(R4_CAL / 'b_bad_pulses.csv')         # bunch numbers that occur twice in a sub-run: velocity unknown
    q = q[~pd.MultiIndex.from_frame(q[['run', 'subrun', 'bunch']].astype({'run': int, 'subrun': str, 'bunch': int})).isin(
        list(bad.itertuples(index=False, name=None)))]
    good = np.unique(q.ntof_run.to_numpy('int64') * 100000 + q.bunch.to_numpy('int64'))
    return np.isin(np.asarray(ntof_run, 'int64') * 100000 + np.asarray(bunch, 'int64'), good)


def denominators(edges_ms: Sequence[float], *, arm: str | None = None, runs: Iterable | None = None,
                 intensity_class: str | None = None) -> pd.DataFrame:
    """What to divide by, per slice of time since the flash (1.05-74 ms).

    ``n_recorded``   triggers DREAM recorded (flash excluded), with or without a Micromegas hit
    ``n_with_hit``   those with a hit: the rows a table made from combined_hits has
    ``n_arm``        recorded triggers whose own wall and plastic were in ``arm`` (``trig_<arm>``); a trigger without a
                     Micromegas hit has no n_TOF flags and is not in it (they are 1.1 %, `arm_unknown`)
    ``n_true``       n_recorded corrected for the dead time (live fraction per run group, intensity class and slice,
                     cal/live_fraction.csv); ``w_live`` = n_recorded / n_true
    ``pulses``, ``protons``   delivered pulses with beam and an n_TOF bunch
    ``ms``           pulses x slice width; n_true / ms is a rate

    ``arm='B'`` counts only the pulses with a charged cathode (:func:`b_usable`, 24 % of all), because ``gated`` B tracks exist
    only there (referee ref_tables, 2026-12-26: without this a rate of B is about 4 times too low).
    ``n_arm`` misses the triggers without a Micromegas hit.  Their arm shares are A 0.19, B 0.39, C 0.22, D 0.19 (raw n_TOF
    pulses, 1,106 of them), so after 26 ms n_arm is 3.0 (A), 5.5 (B), 3.2 (C), 2.8 % (D) too small; ``n_arm_all`` corrects this.

    With ``arm`` (A, C, D) the times of ``cal/hv_exclude.csv`` are taken out of the triggers AND of the pulses.  Cut the tracks
    the same way (``hv_ok``; ``gated`` of stage3_r4 has it).  ``intensity_class``: 'ded' (>= 6e12 protons), 'par' or None.
    To correct a number of tracks for the dead time, divide it by ``w_live``: DREAM is dead for all chambers together."""
    import numpy as np
    E = np.asarray(edges_ms, float)
    if E[0] < 1.05 or E[-1] > 74.0:
        raise ValueError('the live time is known from 1.05 to 74 ms')
    lf = pd.read_csv(R4_CAL / 'live_fraction.csv')
    lo = np.sort(lf.lo_ms.unique())
    cols = ['run', 't_wall', 'ntof_run', 'bunch', 'intensity_e10', 'has_beam', 'in_bunch', 'is_flash', 't_since_flash_ns',
            'no_mm_hit', 'has_flags'] + ([f'trig_{arm}'] if arm else [])
    allr = sorted({'_'.join(f.stem.split('_')[1:3]) for f in triggers_dir().glob('triggers_run_*.parquet')})
    if runs is not None:
        want = {r if str(r).startswith('run_') else f'run_{int(r)}' for r in runs}
        allr = [r for r in allr if r in want]
    k = len(E) - 1
    S = {c: np.zeros(k) for c in ('n_recorded', 'n_with_hit', 'n_arm', 'arm_unknown', 'n_true')}
    pulses = protons = 0.
    for run in allr:
        t = read_triggers(cols, [run])
        t = t[t.in_bunch & t.has_beam & (t.intensity_e10 > 50)]
        if arm in ('A', 'C', 'D'):
            t = t[hv_ok(t.t_wall, arm)]
        if arm == 'B':
            t = t[b_usable(t.ntof_run, t.bunch)]
        cls = np.where(t.intensity_e10 >= 600, 'ded', 'par')
        if intensity_class:
            t, cls = t[cls == intensity_class], cls[cls == intensity_class]
        p = t[['ntof_run', 'bunch', 'intensity_e10']].drop_duplicates(['ntof_run', 'bunch'])
        pulses += len(p)
        protons += p.intensity_e10.sum() * 1e10
        ms = t.t_since_flash_ns.to_numpy(float) / 1e6
        i = np.digitize(ms, E) - 1
        m = ~t.is_flash.to_numpy(bool) & (i >= 0) & (i < k)
        q = lf[lf.runs == ('79-81' if run in ('run_79', 'run_81') else '82-162')]
        f = np.full(len(t), np.nan)
        for c in ('ded', 'par'):
            z = q[q.cls == c].set_index('lo_ms').live_fraction.reindex(lo).to_numpy()
            s = m & (cls == c)
            f[s] = z[np.digitize(ms[s], lo) - 1]
        h = lambda w=None, s=m: np.bincount(i[s], None if w is None else w[s], minlength=k)   # noqa: E731
        S['n_recorded'] += h()
        S['n_with_hit'] += h(s=m & ~t.no_mm_hit.to_numpy(bool))
        S['arm_unknown'] += h(s=m & ~t.has_flags.to_numpy(bool))
        S['n_true'] += h(1 / f)
        if arm:
            S['n_arm'] += h(s=m & t[f'trig_{arm}'].to_numpy(bool))
    d = pd.DataFrame(dict(lo_ms=E[:-1], hi_ms=E[1:], **S))
    if arm:
        d['n_arm_all'] = d.n_arm + NO_HIT_ARM[arm] * d.arm_unknown
    else:
        d = d.drop(columns='n_arm')
    d['w_live'] = d.n_recorded / d.n_true
    d['pulses'], d['protons'] = int(pulses), protons
    d['ms'] = pulses * (d.hi_ms - d.lo_ms)
    return d


#: selection for which cal/early_efficiency.csv was measured: arrival time [ns] and centre of the wall groups 0-3 along x [mm]
EFF_T_ARR = dict(A=(-60., 150.), C=(-60., 180.))
EFF_WALL_X = dict(A=(-132.7, -57.2, 46.0, 128.6), C=(-127.2, -58.8, 57.3, 132.5))
#: share of the late pointing tracks (after 34 ms) that pass it
EFF_LATE_ACC = dict(A=0.961, C=0.895)


def early_efficiency(t_ms, arm: str, intensity_class: str):
    """Tracking efficiency relative to late tracks (r5/cal/early_efficiency.csv); 1 after the last bin.  It is measured per own-arm
    trigger, for tracks in time and at the fired wall group (:func:`efficiency_selection`).  It holds no live time."""
    import numpy as np
    q = pd.read_csv(R5_CAL / 'early_efficiency.csv')
    q = q[(q.arm == arm) & (q.cls == intensity_class)].sort_values('lo')
    if not len(q):
        raise ValueError(f'no early efficiency for {arm} {intensity_class}')
    t = np.asarray(t_ms, float)
    i = np.searchsorted(q.lo.to_numpy(), t, 'right') - 1
    if (i < 0).any():
        raise ValueError(f'the table of {arm} starts at {q.lo.min()} ms')
    return np.where(t < q.hi.max(), q.eff.to_numpy()[i], 1.0)


def efficiency_selection(d: pd.DataFrame, wall_group, arm: str):
    """True for the tracks that :func:`early_efficiency` describes: own trigger, not point-like, in time, within 80 mm of the fired wall
    group.  ``wall_group`` (0-3, NaN = none) is ``wg_<arm>`` of the re-timed matching ($WORK_DATA/ntof_pass2/holistic/match/flags3);
    stage 3 does not hold it.  Without this cut a rate counts unrelated tracks: 3-5 % more in dedicated than in parasitic pulses at
    8-9 ms, 1 % at 11-12 ms.  Divide the rate by ``EFF_LATE_ACC`` to compare with a selection without it."""
    import numpy as np
    g = np.asarray(wall_group, float)
    x = np.asarray(d.x_local + 92.4 * d.tanx, float)
    c = np.where(np.isin(g, range(4)), np.asarray(EFF_WALL_X[arm])[np.nan_to_num(g, nan=0).astype(int) % 4], np.nan)
    lo, hi = EFF_T_ARR[arm]
    return (d.trig_this_arm.fillna(False).to_numpy(bool) & ~d.point_like.fillna(False).to_numpy(bool)
            & d.t_arr_ns.between(lo, hi).to_numpy() & (np.abs(x - c) < 80.))


def _main():
    b = base()
    print(f'{PASS} base {b}')
    for n in ('stage3', 'stage3_vt', 'stage3_r4', 'stage3_r5', 'reco_tree'):
        p = b / n
        k = len(list(p.glob('tracks_run_*.parquet'))) if n.startswith('stage3') else \
            len(list(p.glob('run_*'))) if p.is_dir() else 0
        print(f'  {n:10s} {"present" if p.is_dir() else "MISSING"}  {k}')


if __name__ == '__main__':
    _main()
