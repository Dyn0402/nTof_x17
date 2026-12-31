#!/usr/bin/env python3
"""extract.py [--hv DIR] [--out DIR] [--bulk DIR] -- resistive-strip currents of chambers A-E, every cosmic-bench sub-run.

Inputs : <hv>/<run>/run_config.json and <hv>/<run>/<subrun>/hv_monitor.csv (CAEN monitor, a sample every ~2 s, imon in uA).
Outputs: <out>/per_run_currents.csv (one row per chamber and sub-run), <out>/supply_checks.json (offset, resolution, and the
         board identity from the cathode current), <bulk>/binned_5min.csv (5-minute medians).
Only bench data are read. Nothing of hv_info (it holds the supply login) is read or written.

Selection of the samples (per chamber and sub-run)
  valid    power on, vmon > 0 (the monitor writes -1 when it has lost the supply)
  plateau  |vmon - v0| < 2 V, and more than SETTLE_S after the last sample that was off the set value (removes ramps and the
           charging current after them; in short sub-runs the voltage step sits in the first samples)
  spikes   samples more than max(5 robust sigma, 0.02 uA) above a running median of 101 samples (~3.5 min) are discharge
           recharges: they are left out of the median and spread, and are counted
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

BOARDS = (('Bulked by Arnaud June 12', 'B', 'det2'), ('Det2 Bulked by Arnaud', 'B', 'det2'), ('Bulked by Stephan June 15', 'A', 'det3'),
          ('Was board C', 'E', 'det4'), ('Was board D', 'C', 'det6'), ('Was board B', 'D', 'det7'))
SETTLE_S = 60.
# The run_config of 6-20 was rewritten at the restart of 22 June 08:30 with one chamber only, "mx17_3" on 0:6 / 3:4.
# The cathode current (chamber A: 0.336 uA per kV through its divider, B: < 0.01) shows A on 0:7 and B on 0:6 for the whole
# weekend, as in the 6-19 config. The channels of the 6-19 config are used (see supply_checks.json: identity).
OVERRIDE = {'mx17_det2_det3_weekend_6-20-26': [('A', 'det3', [3, 3], [0, 7]), ('B', 'det2', [3, 4], [0, 6])]}
# channel 3:0 of 16-17 June drew nothing: same reading at 0 and 500 V and no charging current in the ramp -> no load
UNLOADED = {('mx17_det3_ArIso_Test_6-16-26', 'B'), ('mx17_non_and_ZS_Test_6-17-26', 'B')}


def chambers(run, cfg):
    if run in OVERRIDE:
        return [(a, d, r, c, 'cathode current') for a, d, r, c in OVERRIDE[run]]
    out = []
    for d in cfg['detectors']:
        for key, arm, det in BOARDS:
            if key in (d.get('description') or '') and 'resist' in d.get('hv_channels', {}):
                out.append((arm, det, d['hv_channels']['resist'], d['hv_channels'].get('drift'), 'run_config')); break
    return out


def load(f):
    H = pd.read_csv(f); H['t'] = pd.to_datetime(H.timestamp, errors='coerce')
    return H.dropna(subset=['t']).sort_values('t').reset_index(drop=True)


def main():
    here = os.path.dirname(os.path.abspath(__file__)); work = os.environ.get('WORK_DATA', '/tmp')
    ap = argparse.ArgumentParser()
    ap.add_argument('--hv', default='/media/dylan/data/x17/cosmic_bench/Analysis/drift_consistency/hv')
    ap.add_argument('--out', default=os.path.join(here, 'results'))
    ap.add_argument('--bulk', default=os.path.join(work, 'claude-jobs/08e670c7/currents'))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(a.bulk, exist_ok=True)
    rows, bins, zero, ident, notABCDE = [], [], [], [], []
    for rd in sorted(glob.glob(os.path.join(a.hv, '*'))):
        run = os.path.basename(rd); cfg = json.load(open(os.path.join(rd, 'run_config.json')))
        chs = chambers(run, cfg)
        if not chs:
            notABCDE.append(run)
        for f in sorted(glob.glob(os.path.join(rd, '*', 'hv_monitor.csv'))):
            H = load(f); sub = os.path.basename(os.path.dirname(f)); t = H.t.astype('datetime64[ns]').astype('int64').to_numpy() / 1e9
            for c in ('3:0', '3:3', '3:4'):        # reading with the output at 0 V, before a ramp
                if f'{c} vmon' in H:
                    m = (H[f'{c} vmon'].abs() < 1.0) & (H[f'{c} imon'] > -0.04) & (H.index < 6)
                    if m.sum() >= 2:
                        zero.append(dict(run=run, subrun=sub, ch=c, n=int(m.sum()), I0_uA=float(H[f'{c} imon'][m].median())))
            for arm, det, rch, dch, src in chs:
                r, d = f'{rch[0]}:{rch[1]}', f'{dch[0]}:{dch[1]}'
                if f'{r} vmon' not in H:
                    continue
                v, i, v0, p = (H[f'{r} {k}'].to_numpy(float) for k in ('vmon', 'imon', 'v0', 'power'))
                dv, di, dv0 = (H[f'{d} {k}'].to_numpy(float) for k in ('vmon', 'imon', 'v0'))
                valid = (p == 1) & (v > 0); good = valid & (np.abs(v - v0) < 2)
                last_bad = np.maximum.accumulate(np.where(~good, t, -np.inf))
                pl = good & (t - np.maximum(last_bad, t[0]) > SETTLE_S)
                if pl.sum() < 10:                    # sub-runs of about a minute: keep the second half, flagged short
                    pl = good & (np.arange(len(t)) >= len(t) // 2)
                if pl.sum() < 5:
                    continue
                T, I, V = t[pl], i[pl], v[pl]; s = pd.Series(I)
                med = s.rolling(101, center=True, min_periods=5).median()
                sig = 1.4826 * (s - med).abs().rolling(101, center=True, min_periods=5).median()
                spk = (s - med > np.maximum(5 * sig, 0.02)).to_numpy(); q = I[~spk]; tq = T[~spk]
                h = (tq - tq[0]) / 3600; n10 = max(3, len(q) // 10); hrs = (T[-1] - T[0]) / 3600
                row = dict(chamber=arm, det=det, run=run, subrun=sub, t_start=H.t[np.flatnonzero(pl)[0]].isoformat(' ', 'seconds'),
                           hours=hrs, V_set=float(np.median(v0[pl])), V_read=float(np.median(V)),
                           I_uA=float(np.median(q)), I_p16=float(np.percentile(q, 16)), I_p84=float(np.percentile(q, 84)),
                           I_min=float(np.percentile(q, 1)), I_max=float(np.percentile(q, 99)),
                           I_first=float(np.median(q[:n10])), I_last=float(np.median(q[-n10:])),
                           slope_pct_per_h=float(100 * np.polyfit(h, q, 1)[0] / np.median(q)) if hrs > 0.2 else np.nan,
                           I_mean_all=float(I.mean()), spike_frac=float(spk.mean()),
                           spikes_per_h=float((spk[1:] & ~spk[:-1]).sum() / max(hrs, 1e-3)), n=int(len(q)),
                           V_drift=float(np.median(dv0[pl])), V_drift_read=float(np.median(dv[pl])), I_drift_uA=float(np.median(di[pl])),
                           gas=cfg.get('gas'), ch_resist=r, ch_drift=d, identity=src)
                flag = []
                if (run, arm) in UNLOADED: flag.append('no load')
                if hrs < 5 / 60: flag.append('short')
                if abs(row['V_drift_read'] - row['V_drift']) > 0.02 * row['V_drift'] or 1000 * row['I_drift_uA'] > 0.6 * row['V_drift']: flag.append('cathode overcurrent')
                row['flag'] = ';'.join(flag); rows.append(row)
                ident.append((run, arm, src, d, row['V_drift'], 1000 * row['I_drift_uA'] / row['V_drift'] if row['V_drift'] else np.nan, row['flag']))
                b = pd.DataFrame(dict(b=(tq // 300).astype(int), I=q, V=V[~spk])).groupby('b').median()
                for k, g in b.iterrows():
                    bins.append((arm, run, sub, pd.Timestamp(k * 300 + 150, unit='s'), g.V, g.I, row['flag']))
    R = pd.DataFrame(rows).sort_values(['chamber', 't_start']); R.round(5).to_csv(os.path.join(a.out, 'per_run_currents.csv'), index=False)
    pd.DataFrame(bins, columns=['chamber', 'run', 'subrun', 't', 'V', 'I', 'flag']).to_csv(os.path.join(a.bulk, 'binned_5min.csv'), index=False)
    D = pd.DataFrame(ident, columns=['run', 'chamber', 'identity', 'ch_drift', 'Vd', 'I_per_kV', 'flag'])
    D = D[~D.flag.str.contains('cathode|no load')]
    Z = pd.DataFrame(zero); un = [r for r in rows if 'no load' in r['flag']]
    json.dump(dict(
        zero_readings=Z.round(5).to_dict('records'), zero_loaded_uA=[float(x) for x in np.round([Z[Z.ch != '3:0'].I0_uA.min(), Z[Z.ch != '3:0'].I0_uA.median(), Z[Z.ch != '3:0'].I0_uA.max()], 4)],
        unloaded=[dict(run=r['run'], subrun=r['subrun'], V=r['V_set'], I_uA=round(r['I_uA'], 5), hours=round(r['hours'], 2)) for r in un],
        lsb_uA=5e-5, cathode_uA_per_kV={f'{c} {r}': [round(float(g.I_per_kV.min()), 4), round(float(g.I_per_kV.max()), 4)] for (c, r), g in D.groupby(['chamber', 'run'])},
        runs_without_A_to_E=notABCDE), open(os.path.join(a.out, 'supply_checks.json'), 'w'), indent=1)
    print(len(R), 'rows;', 'not A-E:', notABCDE); print(D.groupby(['chamber', 'run']).I_per_kV.agg(['min', 'max']).round(3)); print(Z.to_string())


if __name__ == '__main__':
    main()
