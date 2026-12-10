"""Shared paths and run metadata for the SiPM-wall ageing study."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
_WD = Path(os.environ.get('WORK_DATA', str(Path.home() / 'x17_local')))

#: n_TOF pass-1 scint-stack per-track tables (ntof_scint_stack.extract on stage3_pass1)
STACK = Path(os.environ.get('X17_SCINT_STACK', _WD / 'ntof_pass1/ana/scint_stack/tracks'))
#: per-run flash-tail products of ntof_scint_recovery (pulses.py --hist, flash_summary.py)
RECOVERY = Path(os.environ.get('X17_SCINT_RECOVERY', '/media/dylan/data/x17/scint_stack/recovery'))
PULSEHIST = RECOVERY / 'pulsehist_v3'
SUMMARIES = RECOVERY / 'summaries'
REGISTRY = REPO / 'rerun/ntof/ntof_registry.csv'
INVENTORY = REPO / 'ntof_processing/flash_pull/inputs/run_inventory_2026-10-20.csv'

OUT = Path(os.environ.get('X17_SIPM_AGING_OUT', _WD / 'ntof_sipm_aging'))

ARMS = ('A', 'B', 'C', 'D')
#: lever from the strip plane to the SiPM wall, mm (scint-stack geometry.csv, all arms)
L_WALL = 97.4
#: wall bars ("groups") are 100 mm wide in u; v runs along the bar, SiPMs at both ends
V_BINS = np.arange(-250.0, 251.0, 50.0)


def out_dir(*parts) -> Path:
    d = OUT.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def channel_name(arm: str, g: int, end: int) -> str:
    """Wall channel label: WAL<arm> group g (0-3), end 1/2 = detn 2g+1 / 2g+2."""
    return f'WAL{arm} g{g + 1} ch{2 * g + end}'


def run_table() -> pd.DataFrame:
    """Every n_TOF run with its start time, beam bunches, protons and cumulative protons.

    Protons per run = beam bunches x the run's median PulseIntensity (the inventory has no
    sum).  Cumulative protons count every run of the 2026 EAR2 X17 period from 1 July,
    commissioning included.  The walls' first recorded data are on 9 July (~0.95e18); walls C
    and D's dark noise extrapolates to zero at ~0.77e18, so they were in the area by then.
    """
    r = pd.read_csv(INVENTORY).dropna(subset=['date', 'time'])
    r['t'] = pd.to_datetime(r.date.astype(int).astype(str).str[1:] + r.time.astype(int).astype(str).str.zfill(6),
                            format='%y%m%d%H%M%S')
    r['protons'] = r.n_beam_bunch.fillna(0) * r.median_ppp.fillna(0)
    r.loc[r.n_beam_bunch.fillna(0) == 0, 'protons'] = 0.0
    r = r.sort_values('t').reset_index(drop=True)
    r['cum_protons_end'] = r.protons.cumsum()
    r['cum_protons'] = r.cum_protons_end - 0.5 * r.protons      # mid-run
    return r


def cum_protons_at(t: pd.Series, runs: pd.DataFrame | None = None) -> np.ndarray:
    """Cumulative protons at time(s) t, interpolated between run starts and ends."""
    runs = run_table() if runs is None else runs
    x = runs.t.astype('int64').to_numpy()
    y0 = (runs.cum_protons_end - runs.protons).to_numpy()
    return np.interp(pd.to_datetime(t).astype('int64').to_numpy(), x, y0)


def subrun_times() -> pd.DataFrame:
    """DREAM (run, subrun) -> start time and n_TOF run, from the registry."""
    r = pd.read_csv(REGISTRY, usecols=['run', 'subrun', 't_local', 'ntof_run', 'rclass'])
    r = r.dropna(subset=['t_local'])
    r['t'] = pd.to_datetime(r.t_local)
    return r.groupby(['run', 'subrun'], as_index=False).agg(t=('t', 'min'), ntof_run=('ntof_run', 'first'),
                                                           rclass=('rclass', 'first'))
