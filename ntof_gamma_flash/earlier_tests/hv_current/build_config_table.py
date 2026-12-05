#!/usr/bin/env python3
"""build_config_table.py -- one row per run (Feb and May 2026 tests) with the configuration that matters for the flash
charge, taken from run_config.json / run_table.csv and CORRECTED by the logbooks
($WORK_DATA/nTof_x17/gamma_flash/earlier/logbooks/feb26_logbook.txt, may26_logbook.txt, *_status*.txt).
Every correction is listed in the 'notes' column with its source.  Output: results/run_configuration_table.csv
(run-level) and the helper config_for(campaign, run) used by the comparison scripts."""
import os, sys, json, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import earlier_lib as L

# ---------------------------------------------------------------- February (one chamber, mx17_1, mesh grounded)
# gas change times (local) from the logbook; 'flushing' = first ~5 h after a change (the logbook repeatedly notes the
# gas was not settled: Feb 10 "gas changing ~3 h after the switch at 2 ln/h", Feb 20 "gas seems to take so long to flush")
FEB_GAS_CHANGES = [  # (time, new gas, source)
    ('2026-02-03 19:00', 'He/Eth 96.5/3.5', 'logbook Feb 3: bottles swapped after run 18 ~7 PM'),
    ('2026-02-07 15:20', 'Ar/CF4/Iso 88/10/2', 'logbook Feb 7: changed He -> Ar/CF4/Iso ~3:20 PM'),
    ('2026-02-09 17:00', 'Ar/CF4/CO2 45/40/15', 'logbook Feb 9: flowing ~5 PM (run_42 config still says 88/10/2)'),
    ('2026-02-10 14:00', 'Ar/CF4 90/10', 'logbook Feb 10: switched after run 47 (time approximate)'),
    ('2026-02-16 11:00', 'Ar/CO2 70/30', 'logbook Feb 16: switched ~11 AM (run_62 config still says Ar/CF4)'),
    ('2026-02-20 19:00', 'He/Eth 96.5/3.5', 'logbook Feb 20: changed after run 81'),
    ('2026-02-26 18:30', 'Ar/CO2 70/30', 'logbook Feb 26: new carbon-frame chamber body filled with Ar/CO2 (run 112-113 track the flush)'),
    ('2026-02-27 21:00', 'He/Eth 96.5/3.5', 'logbook Feb 27: access to change gas before run 125'),
    ('2026-03-01 12:00', 'He/Eth 96.5/3.5', 'logbook Mar 1: chamber opened to change the gap 6 -> 11 mm, air flushed out (run 140)'),
]
FEB_GAS_LOW = (60, 62, 'logbook Feb 16: "Gas too low" at the end of the Ar/CF4 bottle (current at 600 V ~2 uA, very different)')


def feb_target(n, cfg_t):
    t = (cfg_t or 'none').lower()
    if n <= 19: return 'Timepix'                      # logbook: Timepix holder over the beam until Wed Feb 4 (runs 17-19 "suspect timepix")
    if n == 23: return 'none (cap on)'
    if 59 <= n <= 61: return 'B4C thin'               # config '5mm (thinner)'; logbook "thinner sample, I believe 2 mm"
    if 'b4c' in t: return 'B4C thin'
    if 'lead' in t: return 'Pb disc'
    if 'carbon' in t: return 'carbon capsule'
    if 'empty' in t: return 'empty holder'
    if 'timepix' in t: return 'Timepix'
    return 'none'


def feb_row(n, cfg, tab):
    start = cfg.get('start_time')
    notes = []
    gas = cfg.get('gas')
    tstart = pd.Timestamp(start)
    gas_lb, tchange, src = None, None, None
    for tc, g, s in FEB_GAS_CHANGES:
        if tstart >= pd.Timestamp(tc): gas_lb, tchange, src = g, pd.Timestamp(tc), s
    if gas_lb and gas_lb != gas:
        notes.append(f'gas corrected {gas} -> {gas_lb} ({src})'); gas = gas_lb
    h_since = (tstart - tchange).total_seconds() / 3600 if tchange is not None else np.nan
    gap = 30 if n <= 68 else (6 if n <= 139 else 11)
    frame = 'Al' if n <= 111 else 'carbon'
    dist = 55 if 119 <= n <= 130 else 20
    position = 'on beam'
    if 51 <= n <= 54: position = 'horizontal on table (cosmic set-up)'; notes.append('logbook Feb 11-12: chamber dismounted, horizontal on a table')
    if n == 55: position = 'corner of the room'; notes.append('logbook Feb 12: run_55 "MM resist scan while in the corner of the room", PS trigger')
    target = feb_target(n, cfg.get('target_type'))
    cap = n == 23 or 56 <= n <= 58
    if cap: notes.append('plastic cap on the beam pipe (logbook Feb 4, Feb 13)')
    if 31 <= n <= 68: notes.append('PE + Pb stack around the beam pipe since Feb 6 (removal not logged)')
    if n in (63, 72, 78, 79, 97, 98): notes.append('Cs-137 source on the target holder (beam-off source scan)')
    if 38 <= n <= 39: notes.append('Cs-137 + Y-88 sources on the chamber')
    if 110 <= n <= 130: notes.append('nBLM detectors installed in EAR2 (Feb 25 - Feb 28, removed in the same access that moved the chamber back to 20 cm)')
    if 122 <= n <= 123: notes.append('chamber wrapped in Al foil')
    if FEB_GAS_LOW[0] <= n <= FEB_GAS_LOW[1]: notes.append(FEB_GAS_LOW[2])
    if n == 82: notes.append('gas-change run, HV changed by hand')
    if n == 139: notes.append('last sub-run ~40 min at 515 V shares the 5-min sub-run name')
    return dict(campaign='feb_beam', run=f'run_{n}', n=n, start=start, chamber='mx17_1', gas=gas, h_since_gas_change=h_since,
                drift_gap_mm=gap, frame=frame, target=target, distance_cm=dist, position=position, cap_on_pipe=cap,
                al_plate=False, mesh='grounded', mesh_injection='n/a', trigger=tab.get('trigger_type', '?'),
                notes='; '.join(notes))


# ---------------------------------------------------------------- May (Det-3 = mx17_3, Det-4 = mx17_4)
MAY_GAS_CHANGES = [
    ('2026-05-13 13:30', 'Ar/CF4 90/10', 'logbook May 13: new Ar/CF4 bottle'),
    ('2026-05-15 16:30', 'Ne/Iso 95/5', 'logbook May 15: Ne/Iso flushing from 4:30 PM at ~10 l/h'),
    ('2026-05-16 17:40', 'He/Eth 96.5/3.5', 'logbook May 16: Ne/Iso ran out, switched to He/Eth 5:40 PM'),
    ('2026-05-17 11:45', 'Ar/CF4/Iso 88/10/2', 'logbook May 17: switched He/Eth -> Ar/CF4/Iso 11:45 AM (run_62, 63 configs still say He/Eth)'),
    ('2026-05-17 19:00', 'Ar/CF4/Iso 88/10/2', 'logbook May 17: new Ar/CF4/Iso bottle ~7 PM (old one nearly empty)'),
]


def may_rows(n, cfg):
    start = cfg.get('start_time'); tstart = pd.Timestamp(start)
    gas = cfg.get('gas'); notes = []
    tchange = pd.Timestamp('2026-05-11 13:00'); src = 'logbook May 11: chambers re-filled with Ar/CF4 after the GDD swap'
    for tc, g, s in MAY_GAS_CHANGES:
        if tstart >= pd.Timestamp(tc):
            if g != gas: notes.append(f'gas corrected {gas} -> {g} ({s})'); gas = g
            tchange, src = pd.Timestamp(tc), s
    h_since = (tstart - tchange).total_seconds() / 3600
    if n <= 44: notes.append('gas line leak (connector mounted backwards) until May 15: gas purity uncertain')
    t = (cfg.get('target_type') or 'none').lower()
    if 35 <= n <= 44: target = 'B4C (misaligned)'; notes.append('logbook: B4C put on after run 34, found misaligned on May 15 (only a small part in the beam)')
    elif n >= 45: target = 'empty carbon capsule'; notes.append('logbook May 15: B4C removed; the empty carbon capsule holder stays in the beam from run 45')
    elif 'carbon' in t: target = 'carbon capsule'
    elif 'b4c' in t: target = 'B4C (misaligned)'
    else: target = t
    if n in (66, 67, 73, 74): notes.append('config says target none; logbook does not record a target change')
    if n in (65, 66, 74): notes.append('Sr-90 source tests (logbook)')
    if n in (13,): notes.append('mesh-injection box disconnected and unpowered (logbook May 12)')
    if n == 18: notes.append('mesh-injection slope increased; 2 mm Al plate put on Det-4 (logbook May 12 9:50 PM; config flag only from run 19)')
    if 33 <= n <= 44: notes.append('Al plate on the back of Det-3 (May 13 6 PM - May 15 4:30 PM)')
    if n == 33: notes.append('logbook: "no box" (mesh injection off)')
    if 21 <= n <= 30: notes.append('noise / DREAM sample-count tests; HV partly off')
    pos3 = 'corner of the room (cosmic mode)' if n >= 72 else 'on beam, ~20 cm'
    out = []
    for det in ('mx17_3', 'mx17_4'):
        if det == 'mx17_4' and n >= 72: continue
        if det == 'mx17_3':
            gap, mesh = 16, 'floating, via injection box'
            inj = 'off' if n in (13,) or n >= 33 else ('on?' if n <= 32 else '?')
            al = False
            pos = pos3
        else:
            gap, mesh, inj = 30, 'grounded', 'n/a'
            al = n >= 18
            pos = 'on beam, ~20 cm'
        out.append(dict(campaign='may_beam', run=f'run_{n}', n=n, start=start, chamber=det, gas=gas, h_since_gas_change=h_since,
                        drift_gap_mm=gap, frame='Al', target=target, distance_cm=20 if 'beam' in pos else np.nan, position=pos,
                        cap_on_pipe=False, al_plate=al, mesh=mesh, mesh_injection=inj, trigger=cfg.get('trigger', 'PS'),
                        zero_suppress=bool(cfg.get('dream_daq_info', {}).get('zero_suppress')),
                        notes='; '.join(notes)))
    return out


def build():
    rows = []
    tab = pd.read_csv(f'{L.HVROOT}/feb_beam/run_table.csv').set_index('run')
    for run in L.all_runs('feb_beam'):
        n = L.run_num(run); cfg = L.run_config('feb_beam', run)
        if not cfg: continue
        rows.append(feb_row(n, cfg, tab.loc[n].to_dict() if n in tab.index else {}))
    for run in L.all_runs('may_beam'):
        n = L.run_num(run); cfg = L.run_config('may_beam', run)
        if not cfg or n < 11: continue        # runs 2-10: cosmics before the beam (chambers in the rack room / bench)
        rows += may_rows(n, cfg)
    df = pd.DataFrame(rows)
    df.to_csv(f'{L.RES}/run_configuration_table.csv', index=False)
    return df


if __name__ == '__main__':
    df = build()
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    print(df.drop(columns=['notes']).to_string())
