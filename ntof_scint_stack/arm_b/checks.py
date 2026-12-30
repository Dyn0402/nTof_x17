"""checks.py -- closure of the samples against each other and variations of the B selection -> checks.txt in $WORK_DATA/ntof_arm_b/.

    python -m ntof_scint_stack.arm_b.checks
"""
import json

import numpy as np
import pandas as pd

from ntof_scint_stack.arm_b.common import ARMS, GEO, OUT, tagged

LOG = []


def say(*x):
    s = ' '.join(str(y) for y in x)
    print(s)
    LOG.append(s)


def rate(x):
    return f'{int(x.lf_on.sum())}/{len(x)} = {x.lf_on.mean():.3f}' if len(x) else '-'


def expected(ref, x, lab, n0=5):
    """Fired muons of sample x against what the 75 mm map of the reference predicts at the same places."""
    c = lambda y: y.assign(i=((y.u_l + 225) // 75).clip(0, 5), j=((y.v_l + 225) // 75).clip(0, 5))
    g = c(ref).groupby(['i', 'j']).lf_on.agg(['mean', 'size'])
    m = c(x).join(g[g['size'] >= n0], on=['i', 'j'], how='inner')
    q = m.groupby(['i', 'j']).agg(k=('lf_on', 'sum'), n=('lf_on', 'size'), p=('mean', 'first'))
    q = q[q.n >= 10]
    d = (q.k / q.n - q.p).abs()
    say(f'{lab}: fired {int(m.lf_on.sum())} of {len(m)}, map predicts {m["mean"].sum():.1f} +- {np.sqrt((m["mean"] * (1 - m["mean"])).sum()):.1f}',
        f'; mean |difference| per square {d.mean():.3f} in {len(q)} squares' if len(q) else '')


def main():
    raw = {s: pd.read_parquet(OUT / f'muons_{s}.parquet') for s in ('own', 'opp', 'wide', 'scint')}
    S = {k: x[x.tag] for k, x in raw.items()}
    A = lambda s, a: S[s][S[s].arm == a]
    say('--- map of one sample used to predict another')
    for a in 'ACD':
        expected(A('own', a), A('wide', a), f'{a}: wide from the own map')
    slow = lambda x: x[np.hypot(x.tu, x.tv) < .5]
    for a in 'AC':
        expected(slow(A('own', a)), slow(A('opp', a)), f'{a}: opp from the own map, both |tan| < 0.5')
    expected(A('wide', 'B'), A('opp', 'B'), 'B: opp from the wide map')
    say('--- efficiency against the total slope of the muon')
    for s in ('own', 'wide'):
        for a in ARMS:
            x = A(s, a)
            if len(x):
                t = np.hypot(x.tu, x.tv)
                say(s, a, *(f'|tan| {lo}-{hi}: {rate(x[(t >= lo) & (t < hi)])}' for lo, hi in ((0, .5), (.5, .8), (.8, 1.7))))
    say('--- outer columns (|u| > 150 mm) and inner ones')
    for s in ('own', 'wide', 'opp'):
        for a in 'BC':
            x = A(s, a)
            if len(x):
                say(s, a, '-u edge', rate(x[x.u_l < -150]), '| inner', rate(x[x.u_l.abs() < 150]), '| +u edge', rate(x[x.u_l > 150]))
    say('--- in-beam map of the liquid (scint-stack code, mostly electrons that punch through): shape along u and v, 100 mm bands, % ')
    for a in ARMS:
        d = OUT / 'scint' / 'ana' if a == 'B' else GEO.parent / 'ana'
        m = pd.read_parquet(d / f'eff_map_{a}.parquet')
        m = m[(m.layer == 'liq_full') & (m['sample'] == 'all_late')]
        for ax, c in (('u', 'x'), ('v', 'y')):
            b = np.floor((m[c] + 250) / 100)
            say(a, ax, *(f'{int(k * 100 - 200)}: {100 * (g.k_on.sum() - g.k_off.sum()) / g.n.sum():.2f} ({int(g.n.sum())})' for k, g in m.groupby(b)))
    say('--- B: variations of the tag')
    mpv = {int(k): v for k, v in json.load(open(OUT / 'mpv.json'))['B'].items()}
    P = raw['wide'][raw['wide'].arm == 'B']
    for lab, kw in (('default', {}), ('MIP range 0.8-1.6', dict(lo=.8, hi=1.6)), ('MIP range 0.4-4', dict(lo=.4, hi=4)), ('30 mm further inside the cell', dict(edge_l=50)), ('gap 30 mm', dict(gap=30, edge_p=35))):
        say(lab, rate(P[tagged(P, mpv, **kw)]))
    for f in (.85, 1.15):
        say(f'MIP reference x {f}', rate(P[tagged(P, {b: m * f for b, m in mpv.items()})]))
    x = P[P.tag]
    say('own trigger', rate(x[x.ntof_arm == 'B']), '| another arm triggered', rate(x[x.ntof_arm != 'B']))
    say('--- accidentals: liquid in the same window 480 ns before the trigger, all tagged muons:', {s: int(S[s].lf_off.sum()) for s in S})
    (OUT / 'checks.txt').write_text('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
