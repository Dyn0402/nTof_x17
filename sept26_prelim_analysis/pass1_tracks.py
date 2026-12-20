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
    return check_distance(_need(os.environ.get('X17_PASS1_VIEW', 'stage3_vt'), 'rerun/ntof/stage3/vt_view.py (+ map_view.py)'))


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
    d = d.drop(columns=tw).rename(columns={c + '_nomap': c for c in tw})
    if 'gated' in tw and 'censored_window' in d.columns:
        d['gated'] = d['gated'].fillna(False).astype(bool) & ~d['censored_window'].fillna(False).astype(bool)
    return d


def _main():
    b = base()
    print(f'{PASS} base {b}')
    for n in ('stage3', 'stage3_vt', 'reco_tree'):
        p = b / n
        k = len(list(p.glob('tracks_run_*.parquet'))) if n.startswith('stage3') else \
            len(list(p.glob('run_*'))) if p.is_dir() else 0
        print(f'  {n:10s} {"present" if p.is_dir() else "MISSING"}  {k}')


if __name__ == '__main__':
    _main()
