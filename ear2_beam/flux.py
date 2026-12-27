"""flux.py -- EAR2 neutrons per nominal pulse (7e12 recorded protons) for OUR campaign (July-August 2026).

Use this for every ABSOLUTE prediction (captures, 12B, 28Al, pairs per pulse). The evaluated file is the flux of
Aug-Sept 2021 (arXiv:2505.00042) per recorded proton. Two things changed: the transformer BCT477 reads about 2 % more protons
now, and the thermal part is a further 2 % low (silicon monitor). Decided by Dylan on 2026-12-27.
Evidence and error budget: rerun/ntof/holistic2/roles/protons/FINDINGS.txt, budget_protons.csv.

    from ear2_beam import flux
    n, edges = flux.per_pulse()          # neutrons per bin and pulse, corrected; edges in eV
    k = flux.factor(E); err = flux.rel_error(E)

Do NOT use it on a prediction that is normalised to our own measured captures, and do not apply it twice.
"""
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent / 'data' / 'Final_evaluated_flux_Phase4_EAR2.root'
THERMAL, OTHER = 0.96, 0.98         # factors at <= 0.1 eV and above


def factor(E):
    """Flux of 2026 over the file, at neutron energy E (eV)."""
    return np.where(np.asarray(E, float) <= 0.1, THERMAL, OTHER)


def rel_error(E):
    """Relative error of the corrected flux: 7 % (to 0.1 eV), 6 % (to 10 keV), 8 % above (no monitor there; inferred)."""
    E = np.asarray(E, float)
    return np.where(E <= 0.1, 0.07, np.where(E <= 1e4, 0.06, 0.08))


def per_pulse(corrected=True):
    """(neutrons per bin and nominal pulse, bin edges in eV)."""
    import uproot
    v, e = uproot.open(FILE)['h_flux_ear2'].to_numpy()          # E dN/dE per pulse
    n = v * np.log(e[1:] / e[:-1])
    return (n * factor(np.sqrt(e[1:] * e[:-1])) if corrected else n), e
