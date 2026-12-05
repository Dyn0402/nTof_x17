"""Reduce one configuration's ROOT chunks (run_configs.py) to compact per-record tables.

Every quantity is the energy deposited [eV] per pulse of 8.5e12 protons at the hall model's
FLUKA normalisation: each event carries its record weight / L (L = uses of each record).
Sums are over the built arms (four for J4, arm A only for E1); divide by the number of arms
for the mean chamber.

Writes in runs/<name>/:
  reduced.parquet  one row per hall record with any deposit: rec, ib (uncollided in-beam),
                   E_drift_<arm>, E_amp_<arm>, E_D_t<0|1>_z<k> (drift energy by time class
                   t < 1 us / >= 1 us and by distance-from-mesh bin k, edges 0.5 1 2 3.6 6 11 16 20
                   25 mm), E_T_<j> (drift energy in the six time windows of the hall runs)
  groups.parquet   one row per (rec, depositing species, birth location, dz class) [drift and amp]
  hists.npz        u, v, w and 10 ns time histograms per arm (eV per pulse)
  meta.json        records, uses, chunks, CPU time
--delete removes the ROOT files afterwards.
"""
import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import uproot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / 'g4'))
from configs import CONFIGS, args, arm_index  # noqa: E402

WORK = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'nTof_x17/gamma_flash/earlier/g4_configs/runs'
DZ_EDGES = [0, 0.5, 1, 2, 3.6, 6, 11, 16, 20, 25, 30.01]
DZC = {-1: 'amp', 0: 'd<0.5', 1: '0.5-6', 2: '6-11', 3: '11-16', 4: '>=16'}


def species(p):
    if p in ('e-', 'e+'):
        return 'electron'
    if p == 'proton':
        return 'proton'
    if p == 'alpha':
        return 'alpha'
    if p in ('deuteron', 'triton', 'He3'):
        return 'd/t/3He'
    if p in ('gamma', 'neutron'):
        return 'local (gamma/neutron step)'
    if p in ('mu-', 'mu+', 'pi-', 'pi+'):
        return 'muon/pion'
    if re.match(r'^[A-Z][a-z]?\d+', p):
        return 'heavy recoil'
    return 'other'


def origin(v, proc):
    if proc == 'primary':
        return 'entering particle'
    if v in ('DriftGas', 'AmpGas'):
        return 'gas'
    if v in ('WindowGapGas', 'WindowBulgeGas'):
        return 'window-gap gas'
    if v in ('GasWindow_Mylar', 'GasWindow_Al'):
        return 'window'
    if v == 'WindowFlange_Al':
        return 'window flange'
    if v == 'GasFrame_Al':
        return 'gas frame'
    if v == 'FieldCagePCB':
        return 'field cage'
    if v.startswith('DriftCathode'):
        return 'cathode'
    if v.startswith('DropIn'):
        return 'drop-in cathode'
    if v in ('Micromesh', 'BulkPillar', 'ResistivePaste', 'ResistLayer') or v.startswith(('MX17Mesh', 'MX17Resist')):
        return 'mesh/resistive'
    if v.startswith(('PCB_', 'MX17PCB')):
        return 'readout board'
    if v in ('SupportPlate_Al',):
        return 'support plate'
    if v in ('FrontPlate', 'BackPlate'):
        return 'Al plate'
    if v.startswith('He3') or v == 'Slab':
        return 'target'
    if v == 'World':
        return 'air'
    if v.startswith(('PlasticScint', 'BackScint', 'LiqScint', 'LS_', 'SiPM')):
        return 'scintillators'
    return 'other'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--delete', action='store_true')
    a = ap.parse_args()
    d = WORK / a.name
    arms = arm_index(a.name)
    files = sorted(glob.glob(str(d / 'c*_t0.root')))
    ev_all, gr_all, H, nrec, Ls = [], [], {}, 0, []
    for f in files:
        with uproot.open(f) as r:
            run = r['FlashRun'].arrays(library='np')
            n, a0, b0 = int(run['nEvents'][0]), int(run['ps_first'][0]), int(run['ps_last'][0])
            L = n / (b0 - a0)
            Ls.append(L)
            nrec += b0 - a0
            e = r['FlashEvt'].arrays(['eventID', 'ps_rec', 'ps_w', 'ps_ib', 'drift', 'amp', 'driftD', 'driftT'],
                                     library='np')
            w = e['ps_w'] / L
            cols = {'eventID': e['eventID'], 'rec': e['ps_rec'], 'ib': e['ps_ib']}
            for i in arms:
                cols[f'E_drift_{i}'] = w * e['drift'][:, i]
                cols[f'E_amp_{i}'] = w * e['amp'][:, i]
            DD = e['driftD'][:, arms].sum(1)          # (n, 2, 10)
            for t in range(2):
                for z in range(DD.shape[2]):
                    cols[f'E_D_t{t}_z{z}'] = w * DD[:, t, z]
            TT = e['driftT'][:, arms].sum(1)
            for j in range(TT.shape[1]):
                cols[f'E_T_{j}'] = w * TT[:, j]
            df = pd.DataFrame(cols)
            ev_all.append(df.drop(columns='eventID').groupby('rec').agg(
                {c: ('first' if c == 'ib' else 'sum') for c in df.columns if c not in ('eventID', 'rec')}))
            g = r['FlashGroup'].arrays(['eventID', 'arm', 'det', 'particle', 'origin_vol', 'origin_proc', 'edep', 'dz'],
                                       library='pd')
            g = g[g['det'].isin([0, 1]) & g['arm'].isin(arms)]
            g = g.merge(pd.DataFrame({'eventID': e['eventID'], 'rec': e['ps_rec'], 'w': w}), on='eventID')
            g['E'] = g['edep'] * g['w']
            g['dz'] = np.where(g['det'] == 1, -1, g['dz'])
            sp = {p: species(p) for p in g['particle'].unique()}
            g['species'] = g['particle'].map(sp)
            g['origin'] = [origin(v, p) for v, p in zip(g['origin_vol'], g['origin_proc'])]
            gr_all.append(g.groupby(['rec', 'species', 'origin', 'dz'], as_index=False)['E'].sum())
            for key in r.keys(cycle=False):
                if key.startswith(('hU_', 'hV_', 'hW_', 'hTfine_', 'hUf_', 'hVf_')):
                    vals, edges = r[key].to_numpy()
                    H[key] = H.get(key, 0) + vals / L
                    H[key + '_edges'] = edges
    ev = pd.concat(ev_all).groupby(level=0).agg(
        {c: ('first' if c == 'ib' else 'sum') for c in ev_all[0].columns}).reset_index()
    for c in ev.columns:
        if c.startswith('E_'):
            ev[c] = ev[c].astype('float32')
    ev.to_parquet(d / 'reduced.parquet', index=False)
    gr = pd.concat(gr_all).groupby(['rec', 'species', 'origin', 'dz'], as_index=False)['E'].sum()
    gr['E'] = gr['E'].astype('float32')
    for c in ('species', 'origin'):
        gr[c] = gr[c].astype('category')
    gr.to_parquet(d / 'groups.parquet', index=False)
    np.savez_compressed(d / 'hists.npz', **H)
    cpu = 0.0
    for lg in glob.glob(str(d / 'c*.log')):
        txt = open(lg).read()
        m = re.findall(r'User=([\d.]+)s', txt)
        if m:
            cpu += float(m[-1])
    meta = dict(name=a.name, args=args(a.name), description=CONFIGS[a.name][4], arms=arms, records=nrec,
                uses_per_record=float(np.mean(Ls)), chunks=len(files), dz_edges_mm=DZ_EDGES,
                dz_classes=DZC, cpu_s_from_logs=cpu, units='eV per 8.5e12-proton pulse, FLUKA normalisation')
    json.dump(meta, open(d / 'meta.json', 'w'), indent=1)
    print(a.name, 'records', nrec, 'rows', len(ev), 'groups', len(gr), 'E_drift',
          float(sum(ev[f'E_drift_{i}'].sum() for i in arms)))
    if a.delete:
        for f in files:
            os.remove(f)


if __name__ == '__main__':
    main()
