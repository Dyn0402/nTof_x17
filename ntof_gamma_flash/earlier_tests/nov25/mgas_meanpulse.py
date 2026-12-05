#!/usr/bin/env python
"""mgas_meanpulse.py -- first mean pulse of the 8 MGAS channels (plein-board strips on the n_TOF DAQ, 3 Dec 2025).

Reads the stream1 heads cached by ntofdaq_inventory.py ($WORK_DATA/.../nov25/ntofdaq/*.head400MB) for runs
222709 (no beam), 222710, 222713, 222714, 222715 (beam). For every event: PKUP waveform (flash time and size)
and the always-kept MGAS block (0-30 us at 1 GS/s; 0-7.5 us at 250 MS/s from 222714 on, per MODH).
The time base of each detector is sample / rate (MODH), both counted from the start of the n_TOF window.

Output: mean MGAS waveform per run class (beam vs no beam), averaged over the 8 channels, aligned to the PKUP
flash; the integral over [t_flash - 0.2 us, t_flash + 3 us] converted to charge on 50 ohm, with its event
spread; figure $WORK_DATA/.../nov25/out/ntofdaq/mgas_mean_pulse.png; table results/mgas_meanpulse.csv.
"""
import glob
import os
import pathlib
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(pathlib.Path.home() / 'PycharmProjects/nTof_x17_DAQ/stream1_monitor'))
from ntof_raw import iter_banks, parse_acqc, parse_eveh  # noqa: E402

import nov_io as io  # noqa: E402

D = os.path.join(io.BASE, 'ntofdaq')
CFG = {  # from MODH (results/ntofdaq_mgas_config.csv): sample rate (GS/s), full scale (mV)
    222709: (1.0, 504.4), 222710: (1.0, 504.4), 222713: (0.25, 103.0), 222714: (0.25, 103.0), 222715: (0.25, 103.0)}
PKUP_RATE = 1.8  # GS/s


def main():
    cfg = pd.read_csv(os.path.join(io.results_dir(), 'ntofdaq_mgas_config.csv'))
    rows, curves = [], {}
    for run in CFG:
        c = cfg[(cfg.run == run) & (cfg.det == 'MGAS')]
        rate = float(c.sample_rate_MHz.iloc[0]) / 1e3 if len(c) else CFG[run][0]
        fs_mV = float(c.full_scale_mV.mean()) if len(c) else CFG[run][1]
        mV_per_count = fs_mV / 65536
        path = glob.glob(os.path.join(D, f'run{run}_0_s1.raw.finished.head*'))[0]
        cur = None
        evs = []
        for _o, tag, _v, pay in iter_banks(path):
            if tag == 'EVEH':
                cur = dict(event=parse_eveh(pay)['event'], m={})
                evs.append(cur)
            elif tag == 'ACQC' and cur is not None:
                det, ch, blks = parse_acqc(pay)
                det = str(det).strip(' \t\r\n\x00')
                x = blks[0][1].astype(np.float64)
                if det == 'PKUP':
                    b = np.median(x[:300])
                    cur['pk_amp'] = (x - b).max()
                    cur['t_flash_ns'] = np.argmax(x - b > 0.5 * (x - b).max()) / PKUP_RATE
                elif det == 'MGAS':
                    cur['m'][ch] = x
        n = min(len(v) for e in evs for v in e['m'].values())
        t = np.arange(n) / rate
        for e in evs:
            ws = np.array([e['m'][k][:n] for k in sorted(e['m'])])
            base = np.median(ws[:, int(0.6 * n):], axis=1, keepdims=True)
            w = (ws - base) * mV_per_count            # mV
            e['w'] = w
            tf = e.get('t_flash_ns', np.nan)
            beam = e.get('pk_amp', 0) > 300
            if beam and np.isfinite(tf):
                sel = (t >= tf - 200) & (t < tf + 3000)
                # integral of V/50 ohm over the window, charge in pC (mV * ns / 50 ohm = pC/1000 * ...)
                q_pC = w[:, sel].sum(axis=1) / rate / 50.0   # mV*ns/ohm = pC
                rms = w[:, int(0.6 * n):].std(axis=1)
                selp = (t >= 11400) & (t < 12800)   # the beam-related feature seen 1.5 us before the PKUP edge
                q_feat = w[:, selp].sum(axis=1) / rate / 50.0
                selc = (t >= 20000) & (t < 21400)   # same length, late control window
                q_ctrl = w[:, selc].sum(axis=1) / rate / 50.0
                rows.append(dict(run=run, event=e['event'], pk_amp=e['pk_amp'], t_flash_ns=tf,
                                 q_feat_pC=q_feat.mean(), q_ctrl_pC=q_ctrl.mean(),
                                 feat_absmax_mV=np.abs(w.mean(axis=0)[selp]).max(),
                                 feat_corr=np.corrcoef(w[:, selp])[np.triu_indices(len(w), 1)].mean(),
                                 q_mean_pC=q_pC.mean(), q_min_pC=q_pC.min(), q_max_pC=q_pC.max(),
                                 noise_rms_mV=rms.mean(), wmin_mV=w[:, sel].min(), wmax_mV=w[:, sel].max()))
        beam_e = [e for e in evs if e.get('pk_amp', 0) > 300]
        nob_e = [e for e in evs if e.get('pk_amp', 0) <= 300]
        for lab, es in (('beam', beam_e), ('nobeam', nob_e)):
            if es:
                curves[(run, lab)] = (t, np.mean([e['w'].mean(axis=0) for e in es], axis=0), len(es),
                                      np.nanmedian([e.get('t_flash_ns', np.nan) for e in es]))
        print(run, 'events', len(evs), 'beam', len(beam_e), 'rate', rate, 'mV/count', round(mV_per_count, 5))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(io.results_dir(), 'mgas_meanpulse.csv'), index=False)
    print(df.groupby('run')[['pk_amp', 't_flash_ns', 'q_feat_pC', 'q_ctrl_pC', 'feat_absmax_mV', 'feat_corr', 'q_mean_pC', 'q_min_pC', 'q_max_pC', 'noise_rms_mV',
                              'wmin_mV', 'wmax_mV']].agg(['mean', 'std']).round(4).T.to_string())
    fig, ax = plt.subplots(3, 1, figsize=(8, 9))
    for (run, lab), (t, m, ne, tf) in curves.items():
        a = ax[0] if lab == 'beam' else ax[1]
        a.plot(t / 1e3, m, lw=0.7, label=f'{run} {lab} ({ne} ev)')
        if lab == 'beam':
            a.axvline(tf / 1e3, color='k', lw=0.5, ls=':')
            z = (t > 11000) & (t < 14000)
            ax[2].plot(t[z] / 1e3, m[z], lw=0.7, label=f'{run}')
    ax[2].axvline(13.25, color='k', lw=0.5, ls=':')
    ax[2].set_xlabel('time in n_TOF window (us), zoom')
    for a in ax:
        a.set_ylabel('mean of 8 strips (mV)')
        a.legend(fontsize=7)
    ax[1].set_xlabel('time in n_TOF window (us); dotted: PKUP flash edge')
    ax[0].set_title('MGAS (8 plein strips on S014, 50 ohm, no preamp), 3 Dec 2025')
    fig.tight_layout()
    fig.savefig(os.path.join(io.out_dir('ntofdaq'), 'mgas_mean_pulse.png'), dpi=130)


if __name__ == '__main__':
    main()
