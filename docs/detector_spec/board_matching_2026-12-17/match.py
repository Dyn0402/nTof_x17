"""match.py -- which notebook PCB became which chamber? Score every assignment on the sheet resistance, then apply the dates.

Boards: direct multimeter readings of the bulk-lab notebook (MOhm). PCB 1 was only read before sanding; PCB 4 was read before and after
(2.5 -> 3.07), so PCB 1 is scaled by 1.23 with 15 % uncertainty. PCB 3 was never read and is chamber C (page 82), so C is not matched.
Chambers: sheet resistance from the charge spread, mean and spread of three readings (../sheet_resistance_2026-12-16/synthesis.json).
Model: ln rho(chamber) = ln R(board) + ln s, with one scale s for all the boards. s is either free, or held to the probe conversion
1.17 +- 0.18 (and 8 % on the conversion of the chamber side). A chamber may also carry a board that was never read ("U").
"""
import itertools, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
syn = json.load(open(H.parent / 'sheet_resistance_2026-12-16/synthesis.json'))
CH = 'ABDE'
# chamber error: spread of the three readings, at least 12 % (they share data, so no division by sqrt 3)
c = {k: (np.log(syn[k]['mean']), max(syn[k]['sd'] / syn[k]['mean'], .12)) for k in CH}
# board error: 12 % (error of a nine-point mean + rounding to 0.5 MOhm); PCB 1 also has the sanding factor
b = {'1': (np.log(4.5 * 3.07 / 2.5), np.hypot(.12, .15)), '2': (np.log(4.0), .15), '4': (np.log(3.07), .12), '6': (np.log(3.0), .12)}
S0, SS = np.log(1.17), np.hypot(.18 / 1.17, .08)
POP = (np.mean([v[0] for v in b.values()]), .30)                 # an unread board: population of the read ones, 30 % scatter


def score(a, prior):
    """chi2 (minimised over the scale), scale, and the chi2 plus the ln(variance) terms, needed to compare with unread boards."""
    d = np.array([c[k][0] - (b[p] if p != 'U' else POP)[0] for k, p in zip(CH, a)])
    v = np.array([c[k][1] ** 2 + (b[p] if p != 'U' else POP)[1] ** 2 for k, p in zip(CH, a)])
    w = 1 / v; W = w.sum() + (prior / SS ** 2); m = ((w * d).sum() + prior * S0 / SS ** 2) / W
    chi = (w * (d - m) ** 2).sum() + prior * ((m - S0) / SS) ** 2
    return chi, np.exp(m), chi + np.log(v).sum()


# 12 June board (B) cannot be PCB 2 or 6, which were measured and sanded on 15 June
def dates(a): return dict(zip(CH, a))['B'] not in ('2', '6')


full = list(itertools.permutations('1246'))
out = {}
for prior, lab in ((0, 'scale free (3 dof)'), (1, 'scale 1.17 +- 0.20 (4 dof)')):
    r = sorted(((*score(a, prior), a) for a in full), key=lambda t: t[0])
    print(f'\n== all four read boards used, {lab}\n chi2  scale   A B D E   dates')
    for x in r[:10]: print(f'{x[0]:5.1f}  {x[1]:.2f}    {" ".join(x[3])}   {"ok" if dates(x[3]) else "excluded"}')
    print(f' ... worst {r[-1][0]:.1f}; {sum(x[0] < 7.8 for x in r)} of 24 have chi2 < 7.8; allowed by the dates {sum(dates(x[3]) for x in r)}')
    out[lab] = [dict(zip(('chi2', 'scale', 'match'), (x[0], x[1], dict(zip(CH, x[3]))))) for x in r]

# with unread boards allowed (PCB 5 or an unnumbered one): probability of each board per chamber
al = sorted({a for n in range(5) for q in itertools.combinations('1246', 4 - n) for a in itertools.permutations(q + ('U',) * n)})
for cut, lab in ((lambda a: True, 'resistance only'), (dates, 'resistance + dates')):
    A = [a for a in al if cut(a)]; L = np.array([score(a, 1)[2] for a in A]); P = np.exp(-.5 * (L - L.min())); P /= P.sum()
    print(f'\n== unread boards allowed, {lab}: {len(A)} assignments, equal prior\n      PCB 1   2    4    6   unread')
    t = {k: {p: sum(q for a, q in zip(A, P) if a[i] == p) for p in '1246U'} for i, k in enumerate(CH)}
    for k in CH: print(f' {k}   ' + ' '.join(f'{100 * t[k][p]:4.0f}' for p in '1246U'))
    for i in np.argsort(-P)[:5]: print('   ', ' '.join(A[i]), f'{100 * P[i]:.0f} %')
    out[lab] = t

# how special is the best match? Boards drawn at random from the same population, unrelated to the chambers
rng = np.random.default_rng(1); best = min(score(a, 0)[0] for a in full); bd = min(score(a, 0)[0] for a in full if dates(a)); keep = dict(b); n = 4000; g = gd = 0
sd = np.std([c[k][0] for k in CH], ddof=1)
for _ in range(n):
    for p in b: b[p] = (rng.normal(1.2, sd), keep[p][1])
    q = [(score(a, 0)[0], dates(a)) for a in full]; g += min(x for x, _ in q) <= best; gd += min(x for x, ok in q if ok) <= bd
b.update(keep); print(f'\nunrelated boards with the same scatter reach as good a best match (free scale) in {100*g/n:.0f} % of the trials, {100*gd/n:.0f} % with the date cut')
out['chance_best'] = [g / n, gd / n]
# robustness: each of the three readings of the charge spread on its own
print('\nbest match per reading of the charge spread (free scale), with the date cut')
C0 = dict(c)
for i, l in enumerate(('pass 1', 'X and Y joint', 'third neighbor')):
    for k in CH: c[k] = (np.log(syn[k]['rho'][i]), .15)
    r = sorted((score(a, 0)[0], score(a, 0)[1], a) for a in full if dates(a)); print(f' {l:15s}', '; '.join(f'{" ".join(x[2])} chi2 {x[0]:.1f}' for x in r[:3]))
c.update(C0)
json.dump(out, open(H / 'match.json', 'w'), indent=1, default=float)
