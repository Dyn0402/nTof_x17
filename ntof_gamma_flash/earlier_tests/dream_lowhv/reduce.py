"""reduce.py -- per-sub-run caches of the flash-in-window DREAM data (Feb/May 2026).

For each (campaign, run, sub-run, FEU) it reads decoded_root, subtracts the per-channel pedestal of
the DAQ's pedestal run (*_ped.prg; falls back to the median of the pre-flash samples), and stores
  per event x channel : area in windows W (ADC x sample), peak and its sample in 0.4-6 us,
                        upper/lower rail flags (raw >= 4090 / <= 5 in 0.4-6 us), pre-flash level
  per event           : channel-mean waveform, per-connector mean waveform [ev, 8, NS]
  per channel         : mean and rms waveform over all events [NS, 512]
  beam                : PS intensity (1e10 p) matched by time (lh_io.beam_e10)
  post-flash hits    : local maxima of each channel after 1.5 us (sample >= 75) that are the
                        largest value within +-HIT_HW samples and exceed HIT_THR ADC above pedestal;
                        stored as flat arrays hit_ev, hit_ch, hit_s (sample), hit_a (ADC), hit_base
                        (mean of the 3 samples HIT_HW..HIT_HW+2 before the maximum)
Windows W (samples of 20 ns): pre 0-20 (0-0.4 us), w1 20-75 (0.4-1.5), w3 20-150 (0.4-3),
w6 20-300 (0.4-6), late 300-NS (6-10.2 us).

    ../../../.venv/bin/python reduce.py feb run_139 [sub ...] [--feus 4 5] [--force]
Output: $WORK_DATA/.../dream_lowhv/cache/<camp>_<run>_<sub>_feu<F>.npz
"""
import argparse
import os

import numpy as np
from scipy.ndimage import maximum_filter1d

import lh_io as io

NPRE = 20
WIN = dict(w1=(20, 75), w3=(20, 150), w6=(20, 300), late=(300, None))
RAIL_HI, RAIL_LO = 4090, 5
HIT_S0, HIT_THR, HIT_HW = 75, 120, 6
SNIP_S0, SNIP_MAX = 200, 4000


def cache_path(camp, run, sub, feu):
    return os.path.join(io.cache_dir(), f'{camp}_{run}_{sub}_feu{feu}.npz')


def load(camp, run, sub, feu):
    p = cache_path(camp, run, sub, feu)
    if not os.path.exists(p):
        return None
    return dict(np.load(p, allow_pickle=True))


def reduce_one(camp, run, sub, feu):
    r = io.load_feu(camp, run, sub, feu)
    if r is None:
        return None
    cube, eid, ts, ns = r
    c = cube.astype(np.float32)
    ped_pre = np.median(c[:, :NPRE, :], axis=1)
    pp = io.prg_pedestal(camp, run, sub, feu)
    if pp is not None and np.all(np.isfinite(pp)):
        ped = np.broadcast_to(pp.astype(np.float32), ped_pre.shape)
    else:
        ped = ped_pre
    s = c - ped[:, None, :]
    out = dict(eventId=eid, timestamp=ts, ns=ns, ped=np.asarray(ped[0]), ped_pre=ped_pre.astype(np.float32),
               used_prg=pp is not None)
    for k, (a, b) in WIN.items():
        out[f'area_{k}'] = s[:, a:b, :].sum(axis=1)
    out['area_pre'] = s[:, :NPRE, :].sum(axis=1)
    w = s[:, 20:300, :]
    out['peak'] = w.max(axis=1)
    out['tpk'] = (w.argmax(axis=1) + 20).astype(np.int16)
    out['neg'] = w.min(axis=1)
    out['rail_hi'] = (cube[:, 20:300, :].max(axis=1) >= RAIL_HI)
    out['rail_lo'] = (cube[:, 20:300, :].min(axis=1) <= RAIL_LO)
    out['rail_hi_any'] = (cube.max(axis=1) >= RAIL_HI)
    out['evwf'] = s.mean(axis=2).astype(np.float32)
    out['evwf_con'] = s.reshape(s.shape[0], ns, 8, 64).mean(axis=3).transpose(0, 2, 1).astype(np.float32)
    out['chwf'] = s.mean(axis=0).astype(np.float32)
    out['chwf_rms'] = s.std(axis=0).astype(np.float32)
    out['noise_pre'] = c[:, :NPRE, :].std(axis=1).astype(np.float32)
    h = s[:, HIT_S0:, :]
    mx = maximum_filter1d(h, size=2 * HIT_HW + 1, axis=1, mode='nearest')
    ism = (h == mx) & (h > HIT_THR) & (cube[:, HIT_S0:, :] < RAIL_HI)
    ism[:, :HIT_HW + 3, :] = False
    e, t, ch = np.nonzero(ism)
    out['hit_ev'] = e.astype(np.int32)
    out['hit_ch'] = ch.astype(np.int16)
    out['hit_s'] = (t + HIT_S0).astype(np.int16)
    out['hit_a'] = h[e, t, ch].astype(np.float32)
    out['hit_base'] = ((h[e, t - HIT_HW, ch] + h[e, t - HIT_HW - 1, ch] + h[e, t - HIT_HW - 2, ch]) / 3).astype(np.float32)
    # waveform snippets of late, isolated, unsaturated hits (single-deposit response): samples -15..+44
    ss = t + HIT_S0
    sel = np.flatnonzero((ss >= SNIP_S0) & (ss + 45 <= ns) & (out['hit_a'] < 3000))
    if len(sel) > SNIP_MAX:
        sel = np.sort(np.random.default_rng(1).choice(sel, SNIP_MAX, replace=False))
    idx = ss[sel][:, None] + np.arange(-15, 45)[None, :]
    out['snip'] = s[e[sel][:, None], idx, ch[sel][:, None]].astype(np.float32)
    out['snip_hit'] = sel.astype(np.int32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('camp')
    ap.add_argument('run')
    ap.add_argument('subs', nargs='*')
    ap.add_argument('--feus', type=int, nargs='*', default=None)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    subs = a.subs or io.list_subruns(a.camp, a.run)
    feus = a.feus or sorted(io.strip_positions(a.camp, a.run).keys())
    for sub in subs:
        first = None
        for feu in feus:
            p = cache_path(a.camp, a.run, sub, feu)
            if os.path.exists(p) and not a.force:
                continue
            out = reduce_one(a.camp, a.run, sub, feu)
            if out is None:
                print('missing', a.run, sub, feu)
                continue
            if first is None:
                ev = out['evwf']
                proxy = np.abs(ev[:, 20:150]).max(1)
                try:
                    bm = io.beam_e10(a.camp, a.run, sub, out['timestamp'], proxy)
                except Exception as e:  # noqa: BLE001
                    print('beam match failed', e)
                    bm = dict(e10=np.full(len(ev), np.nan), offset_s=np.nan, n_match=0, corr=np.nan)
                first = bm
            out['e10'] = first['e10']
            out['beam_offset_s'] = first['offset_s']
            out['beam_n_match'] = first['n_match']
            out['beam_corr'] = first['corr']
            np.savez_compressed(p, **out)
            print(a.run, sub, feu, 'ev', len(out['eventId']), 'match', first['n_match'],
                  'rail_hi', round(float(out['rail_hi'].mean()), 4))


if __name__ == '__main__':
    main()
