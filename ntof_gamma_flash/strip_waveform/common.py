"""Shared loading and constants for the strip-waveform study of the gamma flash.

Data location: the first of
  * the --data argument passed by a script (see `data_dir`),
  * $WORK_DATA/nTof_x17/gamma_flash/mm,
  * /media/ucla/work/nTof_x17/gamma_flash/mm.
Figures go to <data>/../out/strip_waveform/; small tables to ./results/.

Run 224709 (9 Aug 2026): MMA = strip 32 of chamber A's Y view (a comb of 256 pads,
1.56 mm pitch), digitised at 1 GS/s into 50 ohm, 76.96 uV per count, no preamplifier.
Signal convention everywhere in this package: positive = negative-going pulse
(baseline - code), in ADC counts unless stated.
"""
import csv
import os
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = HERE / 'results'

MV_PER_COUNT_AUG = 5043.7915 / 65536          # 224709
MV_PER_COUNT_JUL = {'MMA': 504.149 / 65536, 'MMB': 503.637 / 65536}
R_OHM = 50.0
FC_PER_COUNT_NS_AUG = MV_PER_COUNT_AUG * 1e-3 * 1e-9 / R_OHM * 1e15   # 1.5392
ZS_FILL = -32768
SETTLE_S = 45

L_FLIGHT_M = 19.5
T_GAMMA_NS = L_FLIGHT_M / 0.299792458        # 65.0 ns


def data_dir(arg=None):
    if arg:
        return pathlib.Path(arg)
    wd = os.environ.get('WORK_DATA')
    if wd and (pathlib.Path(wd) / 'nTof_x17/gamma_flash/mm').exists():
        return pathlib.Path(wd) / 'nTof_x17/gamma_flash/mm'
    return pathlib.Path('/media/ucla/work/nTof_x17/gamma_flash/mm')


def fig_dir(data):
    p = pathlib.Path(data).parent / 'out' / 'strip_waveform'
    p.mkdir(parents=True, exist_ok=True)
    return p


def neutron_delay_ns(E_MeV, L=L_FLIGHT_M):
    """Arrival delay of a neutron of kinetic energy E (MeV) relative to a photon."""
    m = 939.565
    g = 1 + np.asarray(E_MeV, float) / m
    beta = np.sqrt(1 - 1 / g**2)
    return L / 0.299792458 * (1 / beta - 1)


def energy_from_delay(dt_ns, L=L_FLIGHT_M):
    """Kinetic energy (MeV) of a neutron arriving dt_ns after the photons."""
    m = 939.565
    t = np.asarray(dt_ns, float) + L / 0.299792458
    beta = L / 0.299792458 / t
    return m * (1 / np.sqrt(1 - beta**2) - 1)


def plateaus():
    rows = []
    with open(REPO / 'ntof_processing/mm_flash/hv_plateaus_224709.csv') as f:
        for r in csv.DictReader(f):
            rows.append(dict(start=int(r['start_s']), end=int(r['end_s']),
                             drift=int(r['A_drift_V']), resist=int(r['A_resist_V']),
                             label=r['start'][11:16]))
    return rows


class Aug:
    """Run 224709, loaded once. `dev` is the baseline-subtracted signal in counts
    (float32, fill masked to 0), one row per bunch in `stats` order."""

    def __init__(self, data=None, load_dev=True):
        d = np.load(data_dir(data) / 'mm_224709.npz')
        self.raw = d
        st = d['stats']
        self.ev = st[:, 0].astype(int)
        self.base = st[:, 1]
        wall = d['wall'][self.ev]
        hh, mm, ss = wall[:, 0] // 10000, (wall[:, 0] // 100) % 100, wall[:, 0] % 100
        self.secs = hh * 3600 + mm * 60 + ss
        pk = np.full(len(d['bunch']), np.nan)
        pkt = np.full(len(d['bunch']), np.nan)
        pu = d['pkup']
        pk[pu[:, 0].astype(int)] = pu[:, 1]
        pkt[pu[:, 0].astype(int)] = pu[:, 2]
        self.pk = pk[self.ev]
        self.pk_t = pkt[self.ev]
        valid = self.pk > 1000
        split = 0.5 * (np.percentile(self.pk[valid], 10) + np.percentile(self.pk[valid], 90))
        self.valid = valid
        self.ded = valid & (self.pk > split)
        self.par = valid & ~self.ded
        self.pk_split = split
        # plateau index per bunch (-1 = settling / outside)
        self.plat = np.full(len(self.ev), -1)
        self.P = plateaus()
        for i, p in enumerate(self.P):
            m = (self.secs >= p['start'] + SETTLE_S) & (self.secs <= p['end'])
            self.plat[m] = i
        if load_dev:
            fl = d['flash'][self.ev]
            fill = fl <= ZS_FILL
            dev = (self.base[:, None] - fl.astype(np.float32)).astype(np.float32)
            dev[fill] = 0.0
            self.fill = fill
            self.dev = dev

    def sel(self, i, cls):
        m = self.plat == i
        return m & (self.ded if cls == 'ded' else self.par)
