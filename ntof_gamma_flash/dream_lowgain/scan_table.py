"""scan_table.py -- deliverable 1: one row per (sub-run, chamber, view) of the run_6 resist-drop scan
(and of the background_0V null runs).

Columns: actual resist / drift voltage (hv_monitor.csv median after the ramp, set and monitored),
resist current, number of events and of flash events (matched to an n_TOF pulse > 50e10 p in the
beam_watcher log; for the nulls, by the DREAM-side flash proxy because the log has no beam for
part of run_5), the fraction of (event, good channel) pairs that reached the upper rail (>= 4090)
or the lower rail (<= 5) inside 0.24-3.0 us, the median un-saturated peak (ADC above pedestal) and
the median integrated waveform (area, ADC x 20 ns sample, 0.24-3.0 us) per channel, overall and per
beam class (dedicated ~8.5e12, parasitic ~4.1e12).

Also writes the good-channel mask used everywhere (results/channel_mask.json):
  - channels whose pedestal-run noise is > 3x the FEU median (noisy)
  - channels with no flash response at full gain (mean peak < 1000 ADC at resistdrop0) (dead);
    in run_6 this is connector 8 of A y (FEU 4) and of B y (FEU 6). The campaign-wide A-x
    connector-8 failure (FEU 3, 22-27 July) does not apply to run_6: that connector responds.

    ../../.venv/bin/python scan_table.py
Outputs: results/scan_table.csv (+ copy in $WORK_DATA/.../out/dream_lowgain/), results/channel_mask.json
"""
import json
import os
import re

import numpy as np
import pandas as pd

import beam_match
import dl_io as io

RAIL_HI, RAIL_LO = 4090, 5
NULLS = [('run_5', 'background_0V'), ('run_4', 'background_0V')]


def cache(run, sub, feu):
    f = os.path.join(io.data_root(), 'cache', run, f'{sub}_feu{feu}.npz')
    return np.load(f) if os.path.exists(f) else None


def drop_of(sub):
    m = re.search(r'resistdrop(\d+)', sub)
    return int(m.group(1)) if m else -1


def flash_proxy(run, sub):
    """FEU-averaged peak-to-peak of the channel-mean waveform, 0.24-1.6 us, averaged over the
    A and D FEUs (1-4), which are not driven to the rails by the pickup."""
    ps = []
    for feu in (1, 2, 3, 4):
        d = cache(run, sub, feu)
        ev = d['evwf']
        ps.append(ev[:, 12:80].max(1) - ev[:, 12:80].min(1))
    return np.mean(ps, axis=0)


def event_classes(run, sub):
    d = cache(run, sub, 3)
    proxy = flash_proxy(run, sub)
    out = dict(proxy=proxy, timestamp=d['timestamp'])
    try:
        m = beam_match.match(run, sub, d['timestamp'], proxy)
        e10 = m['e10']
        out.update(e10=e10, lock_offset=m['offset_s'], n_match=m['n_match'], lock_corr=m['corr'],
                   lock_ambiguous=m['lock_ambiguous'])
    except Exception as exc:  # no log
        e10 = np.full(len(proxy), np.nan)
        out.update(e10=e10, lock_offset=np.nan, n_match=0, lock_corr=np.nan, lock_ambiguous=True,
                   err=str(exc))
    # A lock is used when >= 90 % of the events sit on a logged PS cycle. At high gain the DREAM
    # proxy is railed and cannot confirm the lock (corr ~0); there the lock rests on the count and
    # on the run-start anchor (offsets 6-14 s in every sub-run where corr > 0.9 confirms it).
    good_lock = out['n_match'] >= 0.9 * len(proxy)
    if good_lock:
        flash = e10 > 50
        cls = np.where(e10 > 650, 'ded', np.where(e10 > 50, 'par', 'none'))
    else:
        # nulls: three clear proxy populations (no flash < ~200, parasitic, dedicated)
        flash = proxy > 200
        thr = np.nan
        if flash.sum() > 5:
            pf = np.sort(proxy[flash])
            gaps = np.diff(pf)
            k = np.argmax(gaps)
            thr = 0.5 * (pf[k] + pf[k + 1])
        cls = np.where(~flash, 'none', np.where(proxy > thr, 'ded', 'par'))
    out.update(flash=flash, cls=cls, used_log=good_lock)
    return out


def channel_mask(run='run_6'):
    """Good channels per FEU: not noisy in the day's pedestal run (sigma <= 3x FEU median) and
    responding at full gain (mean flash peak >= 1000 ADC at resistdrop0, where every live channel
    rails). NOTE: the campaign-wide "A x connector 8 dead" (FEU 3 ch 448-511) was 22-27 July; in
    run_6 (4 July) FEU 3 connector 8 responds normally, and instead connector 8 of FEU 4 (A y) and
    FEU 6 (B y) is flat (no flash, no pickup, low noise) = disconnected."""
    fmap = io.feu_table(run)
    mask = {}
    info = {}
    for feu, (arm, view) in fmap.items():
        sig = io.prg_sigma(run, 'scan_drift800_resistdrop0', feu)
        noisy = sig > 3 * np.median(sig)
        d = cache(run, 'scan_drift800_resistdrop0', feu)
        pk = d['peak'].mean(0)
        dead = pk < 1000
        good = ~noisy & ~dead
        mask[feu] = good
        info[str(feu)] = dict(arm=arm, view=view, n_good=int(good.sum()),
                              noisy_ped_sigma_gt_3x_median=np.flatnonzero(noisy).tolist(),
                              dead_no_response_at_full_gain=np.flatnonzero(dead).tolist(),
                              ped_sigma_median=float(np.median(sig)))
    json.dump(info, open(os.path.join(io.results_dir(), 'channel_mask.json'), 'w'), indent=0)
    return mask


def rows_for(run, sub, mask, cls_info):
    hv = io.hv_summary(run, sub)
    fl = cls_info['flash']
    rows = []
    for feu, (arm, view) in io.feu_table('run_6').items():
        d = cache(run, sub, feu)
        if d is None:
            continue
        g = mask[feu]
        hi = d['rmax_win'][fl][:, g] >= RAIL_HI
        lo = d['rmin_win'][fl][:, g] <= RAIL_LO
        pk = d['peak'][fl][:, g]
        ar = d['area'][fl][:, g]
        uns = ~(hi | lo)
        r = dict(run=run, sub=sub, drop=drop_of(sub), arm=arm, view=view, feu=feu,
                 resist_v0=hv[arm]['resist_v0'], resist_vmon=hv[arm]['resist_vmon'],
                 resist_imon_uA=hv[arm]['resist_imon'], drift_v0=hv[arm]['drift_v0'],
                 drift_vmon=hv[arm]['drift_vmon'],
                 n_events=len(fl), n_flash=int(fl.sum()), n_ded=int((cls_info['cls'] == 'ded').sum()),
                 n_par=int((cls_info['cls'] == 'par').sum()), class_from_log=bool(cls_info['used_log']),
                 n_good_ch=int(g.sum()),
                 frac_rail_hi=float(hi.mean()), frac_rail_lo=float(lo.mean()),
                 frac_rail_any=float((hi | lo).mean()),
                 frac_ch_rail_hi_any_event=float(hi.any(0).mean()),
                 med_peak_unsat=float(np.median(pk[uns])) if uns.any() else np.nan,
                 med_peak_all=float(np.median(pk)),
                 med_area_unsat=float(np.median(ar[uns])) if uns.any() else np.nan,
                 med_area_all=float(np.median(ar)),
                 mean_area_all=float(ar.mean()))
        for c in ('ded', 'par'):
            sel = cls_info['cls'][fl] == c
            r[f'mean_area_{c}'] = float(ar[sel].mean()) if sel.any() else np.nan
            r[f'med_peak_{c}'] = float(np.median(pk[sel])) if sel.any() else np.nan
            r[f'frac_rail_hi_{c}'] = float(hi[sel].mean()) if sel.any() else np.nan
        rows.append(r)
    return rows


def main():
    mask = channel_mask()
    subs = sorted(io.list_subruns('run_6', 'scan_drift800'), key=drop_of)
    rows = []
    cls_all = {}
    for sub in subs:
        ci = event_classes('run_6', sub)
        cls_all[('run_6', sub)] = ci
        rows += rows_for('run_6', sub, mask, ci)
    for run, sub in NULLS:
        ci = event_classes(run, sub)
        cls_all[(run, sub)] = ci
        rows += rows_for(run, sub, mask, ci)
    df = pd.DataFrame(rows)
    p = os.path.join(io.results_dir(), 'scan_table.csv')
    df.to_csv(p, index=False, float_format='%.4g')
    df.to_csv(os.path.join(io.out_root(), 'scan_table.csv'), index=False, float_format='%.4g')
    # event classes, for the other scripts
    ev = []
    for (run, sub), ci in cls_all.items():
        for i in range(len(ci['proxy'])):
            ev.append(dict(run=run, sub=sub, i=i, timestamp=int(ci['timestamp'][i]), proxy=ci['proxy'][i],
                           e10=ci['e10'][i], flash=bool(ci['flash'][i]), cls=ci['cls'][i]))
    pd.DataFrame(ev).to_csv(os.path.join(io.results_dir(), 'event_classes.csv'), index=False,
                            float_format='%.5g')
    locks = {f'{run}/{sub}': dict(offset_s=float(ci['lock_offset']), n_match=int(ci['n_match']),
                                  corr=float(np.nan_to_num(ci['lock_corr'], nan=-9)),
                                  ambiguous=bool(ci['lock_ambiguous']), used_log=bool(ci['used_log']))
             for (run, sub), ci in cls_all.items()}
    json.dump(locks, open(os.path.join(io.results_dir(), 'beam_locks.json'), 'w'), indent=0)
    pd.set_option('display.width', 250)
    print(df[['sub', 'arm', 'view', 'resist_vmon', 'n_flash', 'n_ded', 'n_par', 'frac_rail_hi', 'frac_rail_lo',
              'med_peak_unsat', 'med_area_unsat', 'mean_area_all']].to_string(max_rows=400))
    print(p)


if __name__ == '__main__':
    main()
