"""common.py -- shared constants and loaders for the Feb 2026 MGAS strip study (strip_feb)."""
import os, glob, numpy as np

W = os.environ.get('WORK_DATA', '/media/ucla/work')
BASE = f'{W}/nTof_x17/gamma_flash/earlier/strip_feb'
FIG = f'{BASE}/fig'
HERE = os.path.dirname(os.path.abspath(__file__))
RES = f'{HERE}/results'

# MODH full scale (mV) per MGAS detector number in 223009/223011; 16-bit signed ADC -> mV per count = FS/65536
FS_MV = {1: 5043.79150390625, 2: 1009.0146484375, 3: 1008.96337890625, 4: 503.0885314941406}
MV_PER_COUNT = {c: v / 65536.0 for c, v in FS_MV.items()}
# card / channel of each MGAS input (MODH ids)
CARD_CH = {1: (5, 0), 2: (0, 1), 3: (0, 2), 4: (4, 3)}
R_OHM = 50.0
PKUP_SAMPLE_JULY = 13341   # PKUP peak sample in July/August (FINDINGS.md of strip_waveform)
L_FLIGHT_M = 19.5          # EAR2 flight path to the setup, as in the July study


def fc_per_count_ns(c):
    """Charge into 50 ohm for one ADC count during one ns, in fC (no amplifier gain correction)."""
    return MV_PER_COUNT[c] * 1e-3 / R_OHM * 1e-9 * 1e15


def load_ext(run):
    """Concatenate the per-file extractions of a raw run, sorted by bunch time."""
    fs = sorted(glob.glob(f'{BASE}/ext/{run}/f*.npz'))
    fs = [f for f in fs if not f.endswith('.tmp.npz')]
    parts = [dict(np.load(f, allow_pickle=True)) for f in fs]
    out = {}
    for k in parts[0]:
        if k.startswith('zs'):
            out[k] = np.concatenate([p[k] for p in parts if p[k].size], axis=0) if any(p[k].size for p in parts) else np.zeros((0, 7))
        else:
            out[k] = np.concatenate([p[k] for p in parts], axis=0)
    o = np.argsort(out['t_ns'])
    for k in list(out):
        if not k.startswith('zs'):
            out[k] = out[k][o]
    return out


def tof_energy_eV(t_after_flash_ns, L=L_FLIGHT_M):
    """Neutron kinetic energy (relativistic) for an arrival t after the gamma flash at flight path L."""
    c = 0.299792458  # m/ns
    tof = L / c + np.asarray(t_after_flash_ns, float)
    beta = L / (tof * c)
    gam = 1 / np.sqrt(1 - beta ** 2)
    return (gam - 1) * 939.565e6
