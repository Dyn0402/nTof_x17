"""paper_numbers.py -- the numbers Paper I and its technical report quote for the board-to-chamber match (adopted 2026-12-18).

Board side: the probe conversion of each notebook reading (../stephan_bulklab_notes_2026-12-08/rhos_compare.json), in MOhm/sq.
PCB 1 was only read before sanding; it is scaled by the rise of PCB 4 with the sanding (2.5 -> 3.07 MOhm), with 15 % added.
Chamber side (adopted 2026-12-18, Dylan): the sheet resistance from the charge spread, the mean of the three readings of
synthesis.json (pass 1, joint X+Y fit, third-neighbour shape). Uncertainty: the standard deviation of the three readings, at
least 12 % of the value since three values estimate a spread poorly, combined with 5 % on the conversion K. The pass-1
reading alone, with the uncertainties of the earlier report table, is printed as a check.
Prints, per matched chamber, board and chamber values, their ratio, and the common factor and the scatter around it.
Writes paper_numbers.json.
"""
import json
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
MATCH = {'A': 'PCB 2', 'B': 'PCB 4', 'C': 'PCB 3', 'D': 'PCB 6', 'E': 'PCB 1'}       # adopted by Dylan, 2026-12-18
probe = json.load(open(H.parent / 'stephan_bulklab_notes_2026-12-08/rhos_compare.json'))['probe']
syn = json.load(open(H.parent / 'sheet_resistance_2026-12-16/synthesis.json'))
SAND = 3.07 / 2.5
board = {k: (v['mean'], v['sd']) for k, v in probe.items() if 'before' not in k}
m, s = probe['PCB 1 (before sanding)']['mean'], probe['PCB 1 (before sanding)']['sd']
board['PCB 1'] = (m * SAND, m * SAND * np.hypot(s / m, .15))
TAB_ERR = {'A': .8, 'B': .6, 'C': .9, 'D': .4, 'E': .7}                               # report table before 12-18 (E from the SPS beam)

out = {}
KERR = .05
adopted = {k: (syn[k]['mean'], float(np.hypot(max(syn[k]['sd'], .12 * syn[k]['mean']), KERR * syn[k]['mean']))) for k in 'ABCDE'}
for lab, cham in (('mean of three readings (adopted)', adopted),
                  ('pass 1 alone (check)', {k: (syn[k]['rho'][0], TAB_ERR[k]) for k in 'ABCDE'})):
    print(f'\n== chamber values: {lab}\n chamber board    board rho_s    chamber rho_s   chamber/board')
    rows = {}
    for k in 'ABCDE':
        p = MATCH[k]; c, ce = cham[k]
        if p not in board:
            print(f' {k}       {p}    not read       {c:4.1f} +- {ce:.1f}'); rows[k] = dict(board=p, chamber=[c, ce]); continue
        b, be = board[p]; r = c / b; re = r * np.hypot(ce / c, be / b)
        print(f' {k}       {p}    {b:4.1f} +- {be:.1f}     {c:4.1f} +- {ce:.1f}      {r:.2f} +- {re:.2f}')
        rows[k] = dict(board=p, board_rho=[b, be], chamber=[c, ce], ratio=[r, re])
    lr = np.array([np.log(rows[k]['ratio'][0]) for k in 'ABDE'])
    w = np.array([1 / (rows[k]['ratio'][1] / rows[k]['ratio'][0]) ** 2 for k in 'ABDE'])
    f = np.exp((w * lr).sum() / w.sum()); dev = np.exp(lr) / f - 1
    chi2 = (w * (lr - np.log(f)) ** 2).sum()
    print(f' common factor chamber/board {f:.2f} (weighted, 4 chambers); deviations from it '
          + ', '.join(f'{k} {100 * d:+.0f} %' for k, d in zip('ABDE', dev))
          + f'; rms {100 * np.sqrt((dev ** 2).mean()):.0f} %, largest {100 * abs(dev).max():.0f} %; chi2 {chi2:.1f} for 3 dof')
    out[lab] = dict(rows=rows, common_factor=f, deviation={k: d for k, d in zip('ABDE', dev)},
                    rms=float(np.sqrt((dev ** 2).mean())), chi2=chi2)
print('\nadopted chamber values: ' + ', '.join(f"{k} {adopted[k][0]:.1f} +- {adopted[k][1]:.1f}" for k in 'ABCDE'))
print('per reading: ' + '; '.join(f"{k} " + ' / '.join(f'{r:.1f}' for r in syn[k]['rho']) for k in 'ABCDE'))
print('D per reading (1e-4 mm2/ns): ' + '; '.join(f"{k} " + ' / '.join(f'{r:.1f}' for r in syn[k]['D']) for k in 'ABCDE'))
json.dump(out, open(H / 'paper_numbers.json', 'w'), indent=1, default=float)
