#!/usr/bin/env python3
"""
c4_rebuild.py -- the C4 cosmic-muon liquid table rebuilt on y-up tracks, into this study's own directory.

The shared C4 table (/media/dylan/data/x17/calorimetry/c4/liquid_tagged.parquet, 2026-10-08) was built from the cosmic
track tables of the stage-3 y-mirror window (2026-09-07 -> 10-13).  The mirror flipped y and tan y, so every v_l is
mirrored about the arm axis, and the selection of "certainly crossing" muons (predicted plastic bar and wall group
fired) used the mirrored v.  Y_FLIP_AUDIT.md row 14 lists ntof_calorimetry as still to rerun.  For the vertical cell C
the PMT axis is v, so its efficiency profile came out upside down.

This runs ntof_calorimetry.mip_sample.build_cosmic and liquid_salvage.main unchanged, with their output directory
redirected to $WORK_DATA/ntof_liquid_study/c4/ (the beam sample and the C1 per-bar MIP scale are copied from the shared
directory; only the cosmic rows are used here).  The cosmic tracks (ntof_cosmics/results/tracking/k_run_147) were
rebuilt with y_convention "up" on 2026-10-13.

    python -m ntof_liquid_study.data.c4_rebuild
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ntof_calorimetry import mip_sample as MS  # noqa: E402

SHARED = MS.OUT
NEW = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_liquid_study' / 'c4'


def main():
    NEW.mkdir(parents=True, exist_ok=True)
    (NEW / 'c1').mkdir(exist_ok=True)
    shutil.copy2(SHARED / 'mip_beam.parquet', NEW / 'mip_beam.parquet')
    shutil.copy2(SHARED / 'c1' / 'mip_per_bar.csv', NEW / 'c1' / 'mip_per_bar.csv')
    MS.OUT = NEW
    MS.build_cosmic()
    # liquid_salvage and scint_ecal take OUT at import: import them after the redirect
    from ntof_calorimetry import liquid_salvage as LS
    LS.OUT = NEW
    LS.C4 = NEW / 'c4'
    LS.main()


if __name__ == '__main__':
    main()
