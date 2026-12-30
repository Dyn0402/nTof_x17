"""Correct cal/live_fraction.csv before 11 ms (2026-12-26, role eeff of holistic2).

The first table takes the live time from the trigger times and the readout model. The scintillators give a direct check: the
share of coincidences above threshold that have a recorded DREAM trigger within 60 ns. Before 11 ms this share is 4 to 13 %
below the table, and it agrees with the table later. The factor per bin is cal/live_early_factor.csv.
It was measured on runs 84 and later. For runs 79-81 we use the same factor, with half of the correction as extra error.
SUPERSEDED 2026-12-30: the correction stopped at 11 ms with a step, and runs 79-81 were up to 1.4 times too high. The new table
(roles dedi and refdedi of holistic8) is in cal/live_fraction.csv; the values of this script are in its columns *_dec26.
The first values stay in the columns live_fraction_model and rel_err_model, so that running this twice changes nothing."""
import numpy as np
import pandas as pd
from pathlib import Path

CAL = Path(__file__).parent / 'cal'
T0, T1 = 1.2, 11.0        # ms; below 1.2 ms the factor has no useful precision


def main():
    d = pd.read_csv(CAL / 'live_fraction.csv')
    if 'live_fraction_dec26' in d:
        raise SystemExit('live_fraction.csv is the table of 2026-12-30 (round 8); this script would put the old one back')
    if 'live_fraction_model' not in d:
        d['live_fraction_model'], d['rel_err_model'] = d.live_fraction, d.rel_err
    f = pd.read_csv(CAL / 'live_early_factor.csv').set_index(['cls', 'lo_ms'])
    for i, r in d.iterrows():
        k, e = 1., 0.
        if T0 <= r.lo_ms < T1:
            k, e = f.loc[(r.cls, r.lo_ms), ['factor', 'err']]
            e = np.hypot(e / k, (1 - k) / 2 if r.runs == '79-81' else 0.)
        d.loc[i, 'live_fraction'] = round(r.live_fraction_model * k, 5)
        d.loc[i, 'rel_err'] = round(np.hypot(r.rel_err_model, e), 5)
    d.to_csv(CAL / 'live_fraction.csv', index=False)


if __name__ == '__main__':
    main()
