#!/usr/bin/env python
"""runtable.py -- build the run table of the Nov-Dec 2025 test from the DREAM cfg_cpy and RunCtrl logs.

Reads $WORK_DATA/nTof_x17/gamma_flash/earlier/nov25/raw/run_N/{Mx17_datrun_*.cfg_cpy, RunCtrl_*.log}
(fetched by `fetch.py small`) and the .fdf file sizes on EOS are not needed.
Writes results/runtable.csv: run, start (from the file stamp), trigger, mode, samples, sampling period (ns),
latency, FEU-5 Dream register 1 (peaking-time word), register 6 (gain), CM, ZS, events per FEU, run time, rate.

Dream register 1 (FEU 5) is read high word first and decoded by nTof_x17_DAQ/dream_scripts/dream_register_reader
(peaking time, CSA integration constant): 0x881FD003 = 76 ns, 50 us (PS-trigger runs up to 77);
0x891FD023 = 180 ns, 50 us (runs 78+, "Irakli's config"); 0x091FD023 = 180 ns, 5 us (self-trigger runs).
The register-6 word 0xFFFF = 600 fC,
0xAAAA = 200 fC, 0x5555 = 100 fC, 0x0000 = 50 fC (DREAM manual).
"""
import glob
import os
import re
import sys

import pandas as pd

WORK = os.environ.get('WORK_DATA', '/media/ucla/work')
RAW = os.path.join(WORK, 'nTof_x17/gamma_flash/earlier/nov25/raw')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser('~/PycharmProjects/nTof_x17_DAQ/dream_scripts'))
# area (ns) of the unit-peak impulse response of the DREAM shaper model (MX17_Geant response/dream/shaper.py,
# 50 us CSA, no PZC residual), by peaking time
AREA_UNIT = {76: 129.3, 180: 306.1}
GAIN = {'0xffff': 600, '0xaaaa': 200, '0x5555': 100, '0x0000': 50}


def parse_cfg(path):
    d = {}
    feu = {}
    for line in open(path, errors='replace'):
        line = line.split('#')[0].strip()
        if not line:
            continue
        t = line.split()
        if t[:2] == ['Sys', 'NbOfSamples']:
            d['samples'] = int(t[2])
        elif t[:3] == ['Sys', 'DaqRun', 'Trig']:
            d['trig'] = t[3]
        elif t[:3] == ['Sys', 'DaqRun', 'Mode']:
            d['mode'] = t[3]
        elif t[0] == 'Sys' and t[1] == 'Topo':
            d.setdefault('feus', []).append(int(t[3]))
        elif t[0] == 'Feu':
            who = t[1]
            key = ' '.join(t[2:-1]) if t[2] == 'Dream' else t[2]
            val = t[-1] if t[2] != 'Dream' else ' '.join(t[5:])
            if t[2] == 'Dream':
                key = f'Dream{int(t[4]):02d}'
            if t[2] == 'DrmClk':
                key, val = t[3], t[4]
            feu.setdefault(who, {})[key] = val
    g = feu.get('*', {})

    def get(f, k):
        return feu.get(str(f), {}).get(k, g.get(k))
    d['wr_div'] = get(5, 'WrClk_Div')
    d['rd_div'] = get(5, 'RdClk_Div')
    d['dt_ns'] = 10 * float(d['wr_div']) if d['wr_div'] else None
    r1 = get(5, 'Dream01')
    d['dream1_feu5'] = (r1.split()[0] + r1.split()[1][2:]).lower() if r1 else None
    if r1:
        from dream_register_reader import decode_register1
        dec = decode_register1(int(d['dream1_feu5'], 16))
        d['peaking_ns'] = dec['Peaking_time_ns']
        d['csa_tau'] = dec['Integration_time_constant']
        d['area_unit_ns'] = AREA_UNIT.get(d['peaking_ns'])
    r6 = get(5, 'Dream06')
    d['gain_fC'] = GAIN.get(r6.split()[0].lower()) if r6 else None
    r12 = get(5, 'Dream12')
    d['latency'] = int(r12.split()[0], 16) if r12 else None
    for k in ('Feu_RunCtrl_CM', 'Feu_RunCtrl_ZS', 'Feu_RunCtrl_Pd', 'Feu_InterPacket_Delay'):
        d[k.replace('Feu_RunCtrl_', '').replace('Feu_', '')] = get(5, k)
    d['pol_feu5'] = get(5, 'Main_Conf_DreamPol')
    d['feus'] = ' '.join(map(str, d.get('feus', [])))
    return d


def parse_log(path):
    d = {}
    txt = open(path, errors='replace').read()
    m = re.search(r'after total (\d+) events in (\d+) FEUs \((\d+)/FEU\)', txt)
    if m:
        d['events_per_feu'] = int(m.group(3))
    m = re.search(r'RunTime\s+(\d+)h\s*(\d+)m\s*(\d+)s IntRate=\s*([\d.]+)Hz', txt)
    if m:
        d['runtime_s'] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        d['rate_Hz'] = float(m.group(4))
    return d


def main():
    rows = []
    for rd in sorted(glob.glob(os.path.join(RAW, 'run_*')), key=lambda p: int(p.split('_')[-1])):
        run = int(rd.split('_')[-1])
        row = {'run': run}
        cfgs = glob.glob(os.path.join(rd, 'Mx17_datrun_*.cfg_cpy'))
        if cfgs:
            m = re.search(r'(\d{6})_(\d\d)H(\d\d)', cfgs[0])
            row['start'] = f'20{m.group(1)[:2]}-{m.group(1)[2:4]}-{m.group(1)[4:]} {m.group(2)}:{m.group(3)}'
            row.update(parse_cfg(cfgs[0]))
        logs = glob.glob(os.path.join(rd, 'RunCtrl_*.log'))
        if logs:
            row.update(parse_log(logs[0]))
        rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    df.to_csv(os.path.join(HERE, 'results', 'runtable.csv'), index=False)
    with pd.option_context('display.width', 250, 'display.max_rows', 200, 'display.max_columns', 30):
        print(df)


if __name__ == '__main__':
    main()
