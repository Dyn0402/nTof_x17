"""summarize.py -- reduce every (sub-run, FEU) decoded_root file to a small feature cache.

For each event and channel (512 per FEU) it stores, from the raw ADC waveform (400 x 20 ns):
  ped      per-channel pedestal used: the day's pedestal run (*_ped.prg in raw_daq_data); falls back
           to the per-event median of the pre-flash samples 0..NPRE-1 if no .prg exists
  ped_pre  per-event median of the pre-flash samples; pre = mean pre-flash level after subtraction
  rmax/rmin raw max / min over the window; rail_hi = rmax >= 4090, rail_lo = rmin <= 5
  peak     max of (wf - ped) over samples S0..S1 (0.24-3.0 us);  tpk its sample
  area     sum of (wf - ped) over samples S0..SA  (ADC x sample); also area2 over S0..S1
  neg      min of (wf - ped) over S0..S1
Per event: the channel-mean waveform (pedestal-subtracted) [ev, 400], and per connector [ev, 8, 400].
Per channel: the event-mean waveform [400, 512] (float32), and its event-RMS.
eventId and timestamp.

    ../../.venv/bin/python summarize.py --run run_6 [--subs SUB ...] [--force]
Cache: $WORK_DATA/nTof_x17/gamma_flash/dream_lowgain/cache/<run>/<sub>_feu<k>.npz
"""
import argparse
import glob
import os

import numpy as np

import dl_io as io

NPRE = 12          # samples 0..11 (0-0.24 us) are before the flash onset (~0.3 us) in run_6
S0, S1 = 12, 150   # peak search window 0.24-3.0 us
SA = 150           # area window end (exclusive)


def prg_pedestal(run, sub, feu):
    fs = glob.glob(os.path.join(io.subrun_dir(run, sub), 'raw_daq_data', f'*_{feu:02d}_ped.prg'))
    if not fs:
        return None
    ped = np.full(io.NC, np.nan)
    for line in open(fs[0]):
        if not line.startswith('0x'):
            continue
        toks = line.split('--')[1].split()
        # e.g. "0 B0 E0 S0 C 0 D 0-0x3fbf D 1-0x3fc9" -> channel within dream, two dreams
        body = line.split('--')[1]
        c = int(body.split(' C')[1].split('D')[0])
        for part in body.split(' D')[1:]:
            d, v = part.strip().split('-')
            v = int(v, 16)
            if v >= 0x2000:
                v -= 0x4000
            ped[int(d) * 64 + c] = 256 - v      # memory holds (256 - pedestal), 14-bit signed
        del toks
    return ped


def reduce(run, sub, feu):
    r = io.load_feu(run, sub, feu)
    if r is None:
        return None
    cube, eid, ts = r
    c = cube.astype(np.float32)
    ped_pre = np.median(c[:, :NPRE, :], axis=1)             # [ev, ch]
    pp = prg_pedestal(run, sub, feu)
    # The pre-flash samples carry a coherent +-50-100 ADC oscillation that differs per event,
    # so the main pedestal is the day's pedestal run (per channel, constant over events).
    ped = (np.broadcast_to(pp, ped_pre.shape) if pp is not None and np.all(np.isfinite(pp))
           else ped_pre).astype(np.float32)
    s = c - ped[:, None, :]
    w = s[:, S0:S1, :]
    out = dict(
        eventId=eid, timestamp=ts, ped=ped[0], ped_pre=ped_pre, pre=s[:, :NPRE, :].mean(axis=1),
        rmax=cube.max(axis=1).astype(np.int16), rmin=cube.min(axis=1).astype(np.int16),
        rmax_win=cube[:, S0:S1, :].max(axis=1).astype(np.int16),
        rmin_win=cube[:, S0:S1, :].min(axis=1).astype(np.int16),
        peak=w.max(axis=1), tpk=(w.argmax(axis=1) + S0).astype(np.int16), neg=w.min(axis=1),
        area=s[:, S0:SA, :].sum(axis=1), area_full=s[:, S0:, :].sum(axis=1),
        late=s[:, 300:, :].mean(axis=1),
        evwf=s.mean(axis=2).astype(np.float32),
        evwf_con=s.reshape(s.shape[0], io.NS, 8, 64).mean(axis=3).transpose(0, 2, 1).astype(np.float32),
        chwf=s.mean(axis=0).astype(np.float32),
        chwf_rms=s.std(axis=0).astype(np.float32),
        noise_pre=c[:, :NPRE, :].std(axis=1),
    )
    if pp is not None:
        out['pedprg'] = pp
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='run_6')
    ap.add_argument('--subs', nargs='*')
    ap.add_argument('--feus', type=int, nargs='*', default=list(range(1, 9)))
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    subs = a.subs or io.list_subruns(a.run)
    cdir = os.path.join(io.data_root(), 'cache', a.run)
    os.makedirs(cdir, exist_ok=True)
    for sub in subs:
        for feu in a.feus:
            f = os.path.join(cdir, f'{sub}_feu{feu}.npz')
            if os.path.exists(f) and not a.force:
                continue
            o = reduce(a.run, sub, feu)
            if o is None:
                print('missing', sub, feu)
                continue
            np.savez_compressed(f, **o)
        print('done', sub, flush=True)


if __name__ == '__main__':
    main()
