#!/usr/bin/env python3
"""
spe_tail.py -- the single-photoelectron (SPE) amplitude of the four n_TOF liquid cells,
measured on raw waveforms.

Every zero-suppressed (ZS) block of a liquid channel starts 259 samples (1 ns each) before
its threshold crossing and runs ~510 samples after it.  The light of a pulse arrives over
~150 ns (the slow component of LAB), so the late part of a block holds photoelectrons
that arrive one at a time.  The pre-trigger part holds the odd dark pulse.  We find every
small, isolated pulse in those quiet regions and histogram its amplitude and its area.
If the cells really made ~1 pe/MeV, the SPE peak is the unit in which the whole muon
spectrum must be counted.

Inputs: flash_pull ROOT files (signed int16 samples, 0.0306 mV/ADC), any number.
Only blocks later than LATE_NS after the flash are used, to stay away from the flash tail.

    python -m ntof_liquid_study.data.spe_tail <flash_*.root> [...] --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import uproot

MV_PER_ADC = 0.0306
DETS = {8: 'LIQA', 9: 'LIQB', 10: 'LIQC', 11: 'LIQD'}
LATE_NS = 1_000_000          # 1 ms after t = 0
PRE = 259                    # samples before the threshold crossing
BASE_N = 200                 # baseline from the first 200 samples
TAIL_FROM = 60               # tail search starts this many ns after the main peak
REFL = (150, 280)            # a reflection of the main pulse sits here (197-239 ns): excluded
MAIN_AREA = (-10, 150)       # main-pulse area window around its peak, ns
SEARCH_THR_MV = float(__import__('os').environ.get('SPE_THR', 1.8))         # ~3 sigma of the 0.57 mV noise, on the 3-sample sum / 3
ISO_NS = 12                  # nothing above SEARCH_THR within +-ISO_NS of a candidate
AREA_WIN = (-4, 10)          # area window around the peak, ns


def candidates(x: np.ndarray, lo: int, hi: int) -> list:
    """Isolated local maxima of x (positive-going, mV) in [lo, hi)."""
    out = []
    if hi - lo < 2 * ISO_NS + 5:
        return out
    sm = np.convolve(x, np.ones(3) / 3, mode='same')
    seg = sm[lo:hi]
    above = np.where(seg > SEARCH_THR_MV)[0]
    if len(above) == 0:
        return out
    # group contiguous runs above threshold
    splits = np.where(np.diff(above) > 1)[0] + 1
    for run in np.split(above, splits):
        k = lo + run[np.argmax(seg[run])]
        if k - ISO_NS < lo or k + ISO_NS >= hi:
            continue
        nb = np.r_[sm[k - ISO_NS:k - 3], sm[k + 4:k + ISO_NS]]
        if np.any(nb > SEARCH_THR_MV):
            continue
        a0, a1 = k + AREA_WIN[0], k + AREA_WIN[1]
        out.append((x[k], sm[k], x[a0:a1].sum(), k))
    return out


def scan(path: str, max_blocks: int | None) -> dict:
    t = uproot.open(path)['blocks']
    res = {d: dict(tail=[], pre=[], tail_dt=[], main=[], main_area=[], n_blocks=0, noise=[]) for d in DETS.values()}
    mean_wf = {d: [np.zeros(600), 0] for d in DETS.values()}
    mean_small = {d: [np.zeros(600), 0] for d in DETS.values()}   # muon-sized pulses, 20-60 mV
    mean_spe = {d: [np.zeros(60), 0] for d in DETS.values()}      # dark SPE pulses, peak at index 20
    for a in t.iterate(['det', 'tof0', 'n', 'samples'], library='np', step_size=200_000,
                       entry_stop=max_blocks):
        for i in np.where(np.isin(a['det'], list(DETS)) & (a['tof0'] > LATE_NS))[0]:
            d = DETS[int(a['det'][i])]
            s = a['samples'][i].astype(np.float64) * MV_PER_ADC
            if len(s) < PRE + 300 or np.any(a['samples'][i] == -32768):
                continue
            b = np.median(s[:BASE_N])
            x = b - s                      # liquids are negative-going
            noise = x[:BASE_N].std()
            if noise > 1.0:                # a pulse in the baseline region
                continue
            r = res[d]
            r['n_blocks'] += 1
            r['noise'].append(noise)
            kmain = PRE - 5 + int(np.argmax(x[PRE - 5:PRE + 40]))
            amain = x[kmain]
            r['main'].append(amain)
            # pre-trigger region: dark pulses
            for c in candidates(x, 10, PRE - 30):
                r['pre'].append(c[:3])
                k = c[3]
                if 1.5 < c[0] < 12 and k >= 20 and k + 40 <= PRE - 30:
                    mean_spe[d][0] += x[k - 20:k + 40]
                    mean_spe[d][1] += 1
            # tail: single photoelectrons of the slow component
            segs = [(kmain + TAIL_FROM, kmain + REFL[0]), (kmain + REFL[1], len(x) - 5)]
            for lo, hi in segs:
                for c in candidates(x, lo, min(hi, len(x) - 5)):
                    r['tail'].append(c[:3] + (amain,))
                    r['tail_dt'].append(c[3] - kmain)
            if len(x) > kmain + MAIN_AREA[1]:
                r['main_area'].append((amain, x[kmain + MAIN_AREA[0]:kmain + MAIN_AREA[1]].sum()))
            if 30 < amain < 400 and len(x) >= kmain + 500:
                w = x[kmain - 100:kmain + 500]
                mean_wf[d][0] += w / amain
                mean_wf[d][1] += 1
            if 20 < amain < 60 and len(x) >= kmain + 500:
                mean_small[d][0] += x[kmain - 100:kmain + 500] / amain
                mean_small[d][1] += 1
    out = {}
    for d, r in res.items():
        out[d] = {k: np.asarray(v) for k, v in r.items() if k != 'n_blocks'}
        out[d]['n_blocks'] = r['n_blocks']
        n = max(mean_wf[d][1], 1)
        out[d]['mean_wf'] = mean_wf[d][0] / n
        out[d]['n_wf'] = mean_wf[d][1]
        out[d]['mean_small'] = mean_small[d][0] / max(mean_small[d][1], 1)
        out[d]['n_small'] = mean_small[d][1]
        out[d]['mean_spe'] = mean_spe[d][0] / max(mean_spe[d][1], 1)
        out[d]['n_spe'] = mean_spe[d][1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-blocks', type=int, default=None)
    args = ap.parse_args()
    outd = Path(args.out)
    outd.mkdir(parents=True, exist_ok=True)
    allr: dict = {}
    for f in args.files:
        r = scan(f, args.max_blocks)
        for d, v in r.items():
            if d not in allr:
                allr[d] = v
                continue
            for k in ('tail', 'pre', 'tail_dt', 'main', 'main_area', 'noise'):
                if len(v[k]):
                    allr[d][k] = np.concatenate([allr[d][k], v[k]]) if len(allr[d][k]) else v[k]
            for wk, nk in (('mean_wf', 'n_wf'), ('mean_small', 'n_small'), ('mean_spe', 'n_spe')):
                n0, n1 = allr[d][nk], v[nk]
                if n0 + n1:
                    allr[d][wk] = (allr[d][wk] * n0 + v[wk] * n1) / (n0 + n1)
                allr[d][nk] = n0 + n1
            allr[d]['n_blocks'] += v['n_blocks']
        print(f, {d: (v['n_blocks'], len(v['tail'])) for d, v in r.items()}, flush=True)
    store = {}
    for d, v in allr.items():
        for k, x in v.items():
            store[f'{d}_{k}'] = np.asarray(x)
    np.savez_compressed(outd / 'spe_tail.npz', **store)
    summ = {d: dict(n_blocks=int(v['n_blocks']), n_tail=len(v['tail']), n_pre=len(v['pre']),
                    noise_mv=float(np.median(v['noise'])) if len(v['noise']) else None)
            for d, v in allr.items()}
    (outd / 'spe_tail_summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
