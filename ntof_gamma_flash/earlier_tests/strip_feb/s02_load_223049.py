#!/usr/bin/env python
"""s02_load_223049.py -- read Dylan's local copy of run 223049 (MGAS_2, one TH1F per bunch, 10-25 us, raw ADC
counts), give each bunch a wall-clock time by aligning the trigger numbers with the BCT bunch list
(FTN.BCT.477 intensities, dedicated > 600e10, parasitic 100-600e10), attach the DREAM run_131 HV
(resist 2:0, drift 5:0) and write one cache: $WORK_DATA/.../strip_feb/cache/run223049.npz."""
import os, glob, numpy as np, pandas as pd, uproot

W = os.environ.get('WORK_DATA', '/media/ucla/work')
BASE = f'{W}/nTof_x17/gamma_flash/earlier/strip_feb'
SRC = os.path.expanduser('~/x17/feb_beam/ntof_daq_data/run223049')
BCT = os.path.expanduser('~/x17/feb_beam/ntof_bunch_intensities')
RUN_START = pd.Timestamp('2026-02-28 15:02:06', tz='Europe/Zurich')   # n_TOF run 223049 (Dylan's script)
RUN_STOP = pd.Timestamp('2026-02-28 16:34:24', tz='Europe/Zurich')


def load_bct():
    ds = []
    for f in sorted(glob.glob(f'{BCT}/*.csv')):
        d = pd.read_csv(f, skiprows=2); d.columns = ['t', 'I']; ds.append(d)
    d = pd.concat(ds).drop_duplicates('t').sort_values('t').reset_index(drop=True)
    d['dt'] = pd.to_datetime(d.t, unit='us', utc=True).dt.tz_convert('Europe/Zurich')
    return d


def main():
    files = []
    for s in sorted(os.listdir(SRC)):
        for n in os.listdir(f'{SRC}/{s}'):
            p = n.split('_')
            files.append((int(p[4]), p[0], f'{SRC}/{s}/{n}'))
    files.sort()
    trig = np.array([f[0] for f in files]); cls = np.array([f[1] for f in files])
    wf = np.zeros((len(files), 15000), np.float32)
    for k, (_, _, p) in enumerate(files):
        with uproot.open(p) as f:
            h = f[f.keys()[0]]
            v = h.values(); e = h.axis(0).edges()
            assert len(v) == 15000 and e[0] == 10000
            wf[k] = v
    # BCT alignment
    bct = load_bct()
    w = bct[(bct.dt >= RUN_START - pd.Timedelta('10min')) & (bct.dt <= RUN_STOP + pd.Timedelta('10min')) & (bct.I > 100)]
    w = w.reset_index(drop=True)
    bcls = np.where(w.I.values > 600, 'D', 'P')
    nmax = trig.max()
    best = None
    for off in range(-200, len(w) - 1):
        idx = trig - 1 + off
        ok = (idx >= 0) & (idx < len(w))
        if ok.sum() < 0.9 * len(trig):
            continue
        m = (bcls[idx[ok]] == cls[ok]).mean()
        dtmin = (w.dt.iloc[idx[ok]] - RUN_START).abs().min() if True else 0
        if best is None or m > best[1]:
            best = (off, m, ok.sum())
    off, m, nok = best
    idx = trig - 1 + off
    t_bunch = np.array([w.dt.iloc[i].value if 0 <= i < len(w) else -1 for i in idx], dtype=np.int64)
    inten = np.array([w.I.iloc[i] if 0 <= i < len(w) else np.nan for i in idx])
    print(f'BCT alignment: offset {off}, class agreement {m:.4f} over {nok} bunches')
    print('first/last bunch time', pd.Timestamp(t_bunch[0], tz='UTC').tz_convert('Europe/Zurich'),
          pd.Timestamp(t_bunch[-1], tz='UTC').tz_convert('Europe/Zurich'))
    # HV
    hv = []
    for f in sorted(glob.glob(f'{BASE}/hv/run_131/*/hv_monitor.csv')):
        d = pd.read_csv(f); d['sub'] = f.split('/')[-2]; hv.append(d)
    hv = pd.concat(hv)
    hv['dt'] = pd.to_datetime(hv.timestamp).dt.tz_localize('Europe/Zurich')
    hv = hv.sort_values('dt').reset_index(drop=True)
    tb = pd.DataFrame({'dt': pd.to_datetime(t_bunch, utc=True).tz_convert('Europe/Zurich'), 'k': np.arange(len(trig))})
    mm = pd.merge_asof(tb.sort_values('dt'), hv[['dt', '2:0 vmon', '2:0 imon', '5:0 vmon', 'sub']], on='dt',
                       direction='backward', tolerance=pd.Timedelta('10s')).sort_values('k')
    # time since the last setpoint change (settling)
    hv['set'] = hv['sub']
    chg = hv.dt[hv['sub'] != hv['sub'].shift()].values
    tsince = np.array([(t - chg[chg <= t].max()) / np.timedelta64(1, 's') if (chg <= t).any() else np.nan
                       for t in tb.dt.values.astype('datetime64[ns]')])
    os.makedirs(f'{BASE}/cache', exist_ok=True)
    np.savez(f'{BASE}/cache/run223049.npz', wf=wf, trig=trig, cls=cls, t_ns=t_bunch, bct=inten,
             resist=mm['2:0 vmon'].values, imon=mm['2:0 imon'].values, drift=mm['5:0 vmon'].values,
             sub=mm['sub'].astype(str).values, tsince=tsince)
    print(pd.Series(mm['sub'].astype(str).values).value_counts().sort_index().to_string())


if __name__ == '__main__':
    main()
