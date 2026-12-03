"""look_waveforms.py -- first look at the flash waveforms of one FEU across several sub-runs.

For each requested sub-run it plots (a) the mean over events of the pedestal-subtracted
waveform, averaged over all 512 channels and over 8 groups of 64 channels (connectors), and
(b) single-event single-channel waveforms. The pedestal is the per-channel, per-event median
of the first NPRE pre-flash samples.

    ../../.venv/bin/python look_waveforms.py --run run_6 --feu 3 \
        --subs scan_drift800_resistdrop0 scan_drift800_resistdrop200 scan_drift800_resistdrop310

Output: $WORK_DATA/nTof_x17/gamma_flash/out/dream_lowgain/look_<run>_feu<feu>.png
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import dl_io as io  # noqa: E402

NPRE = 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='run_6')
    ap.add_argument('--feu', type=int, default=3)
    ap.add_argument('--subs', nargs='+', required=True)
    ap.add_argument('--chans', type=int, nargs='+', default=[40, 150, 260, 370, 480])
    a = ap.parse_args()
    n = len(a.subs)
    fig, ax = plt.subplots(n, 3, figsize=(17, 3.2 * n), squeeze=False)
    t = np.arange(io.NS) * io.DT_NS / 1000
    for i, sub in enumerate(a.subs):
        r = io.load_feu(a.run, sub, a.feu)
        if r is None:
            continue
        c = r[0].astype(np.float32)
        ped = np.median(c[:, :NPRE, :], axis=1)
        s = c - ped[:, None, :]
        mw = s.mean(axis=0)  # [NS, NC]
        ax[i, 0].plot(t, mw.mean(axis=1), 'k', lw=1.5, label='all')
        for g in range(8):
            ax[i, 0].plot(t, mw[:, g * 64:(g + 1) * 64].mean(axis=1), lw=0.7, label=f'con {g + 1}')
        ax[i, 0].set_title(f'{sub} FEU{a.feu}: mean over events')
        ax[i, 0].legend(fontsize=6, ncol=3)
        for ch in a.chans:
            ax[i, 1].plot(t, c[0, :, ch], lw=0.7, label=f'ch{ch}')
            ax[i, 2].plot(t[:150], c[5, :150, ch], lw=0.7, label=f'ch{ch}')
        ax[i, 1].set_title('event 0, raw ADC')
        ax[i, 2].set_title('event 5, raw ADC, first 3 us')
        ax[i, 1].legend(fontsize=6)
        for j in range(3):
            ax[i, j].grid(alpha=.3)
            ax[i, j].set_xlabel('t [us]')
    plt.tight_layout()
    out = os.path.join(io.out_root(), f'look_{a.run}_feu{a.feu}.png')
    plt.savefig(out, dpi=80)
    print(out)


if __name__ == '__main__':
    main()
