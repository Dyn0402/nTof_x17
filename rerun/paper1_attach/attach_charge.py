#!/usr/bin/env python3
"""attach_charge_v2.py -- Paper I 'attachment_charge' figure (Fig. 13), same look as rerun/paper1_spsfigs/attach_charge.py,
with the fit underneath it fixed (2026-12-17, scratch copy; nothing in the repo is written).

What changed against attach_charge.py, and why:
  * NO FITTED ELECTRONICS.  The response is the impulse template measured on the bench (chamber A, X view;
    cloud_basics results/template_det3_x.json, gasfit's `tmpl` arm).  The 4-parameter shaper fitted on run71 is gone: at
    the quoted gap it railed at its order bound and put a negative response 1000 ns before the pulse.
  * NO FITTED GAP.  Chamber E's geometric gap, 28.6 +- 0.5 mm (rerun/det4_gap: strip extent of inclined tracks, no v and
    no pulse model).  Fields are HV / 28.6 mm: 245 / 157 / 96 V/cm for run71, 245 V/cm for run55 d700.
  * THE DRAWN DECAY IS A PREDICTION.  For each gas the water is set by the drawn column (its length: v = gap / T, at
    245 V/cm the whole column is inside the record) and the O2 is fitted to the columns at the LOWER drift fields, which
    are not drawn (run71: 157 and 96 V/cm, X and Y; run55: 210, 175 and 140 V/cm).  On the drawn stack only t0 and the
    amplitude are free once the water is set, so the fall of the solid curve was not fitted to the points under it.
  * NO BORROWED ZERO-SUPPRESSION CORRECTION on the Ar/CO2 stacks.  The run71 emulation leaves 1-3 % of the plateau before
    the column where the real zero-suppressed runs have 6-18 %, and adding it made the run55 fits worse (X chi2 292 -> 140,
    Y 132 -> 62 per 55 points).  The Ar/CO2 model is the plain gas model; the caption says the data are zero-suppressed.
  * Ar/CO2 uses the X view only, and says so: the Y view of the same tracks gives about half the O2 (printed below).
  * 'same water, no O2' is drawn at the SAME time offset as the solid curve (O2 does not move the start of the column) and
    normalised to the same plateau window.  Refitting t0 for it, as before, slid the flat box off the leading edge in (c).
    The chi2 quoted for 'no O2' still lets t0 and the amplitude refit (the most favourable case for no O2).
  * The bench column in (a) gets the SAME model (Magboltz Ar/iC4H10 + water, bench template, chamber A's gap 28.19 mm)
    with no O2: thin line.  --no-bench-model drops it.
  * chi2 AND the rms residual in % of the plateau are printed for every drawn stack, with and without O2: neighbouring
    points are 0.89 correlated (the response is 300 ns wide on 60 ns samples), so chi2/n is not a goodness of fit.

Inputs: --stacks DIR with the gas_stacks.py products (EOS .../x17rerun/sps_gasfit/stacks/): run71_raw__raw{700,450,275},
run55_flatdrift__d{700,600,500,400}; rerun/paper1_gas/results/twov.json for the bench column.
Outputs (--out DIR, default this script's figures/): attachment_charge.{pdf,png,csv} and fit_summary.json.
--panel-c pred96 draws run71 at 96 V/cm in (c) instead of Ar/CO2 (then (b) is fitted at 245 V/cm alone and (c) is its
prediction); default 'co2'.
"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.environ.get('PAPER1_ATTACH_DATA', os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper1_attach'))

sys.path[:0] = [os.path.join(REPO, 'papers'), os.path.join(REPO, 'rerun', 'sps_gasfit')]
GAP = 28.6               # chamber E, geometric (rerun/det4_gap/README.md), +- 0.5 mm
GAP_BENCH = 28.19        # chamber A interior gap (rerun/paper1_gas/pg_twov.GAP_REF)
PLAT = (250.0, 450.0)    # ns after the column start: the normalisation window of every curve
CF4 = dict(gas='beam', draw='run71_raw__raw700', others=['run71_raw__raw450', 'run71_raw__raw275'], views='xy',
           W=np.arange(1.30, 1.9001, 0.0125), A=np.arange(0.0, 0.2001, 0.005))
CO2 = dict(gas='co2', draw='run55_flatdrift__d700', others=['run55_flatdrift__d600', 'run55_flatdrift__d500', 'run55_flatdrift__d400'],
           views='x', W=np.arange(1.20, 2.2001, 0.025), A=np.arange(0.0, 0.2501, 0.00625))


def t_half(t, m):
    mx = np.nanmax(m); i = int(np.argmax(m >= 0.5 * mx))
    return float(np.interp(0.5 * mx, [m[i - 1], m[i]], [t[i - 1], t[i]]))


def parab_min(x, c):
    """minimum of a chi2 scan, refined with a parabola through the three lowest neighbours."""
    i = int(np.argmin(c))
    if i in (0, len(x) - 1):
        return float(x[i])
    p = np.polyfit(x[i - 1:i + 2], c[i - 1:i + 2], 2)
    return float(-p[1] / (2 * p[0])) if p[0] > 0 else float(x[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stacks', default=os.path.join(DATA, 'stacks'))
    ap.add_argument('--out', default=os.path.join(HERE, 'figures'))
    ap.add_argument('--panel-c', choices=('co2', 'pred96'), default='co2')
    ap.add_argument('--no-bench-model', action='store_true')
    ap.add_argument('--no-jackknife', action='store_true')
    ap.add_argument('--gap', type=float, default=None, help='systematic arm only: another drift gap for chamber E [mm] (28.1 / 29.1 = +- 0.5 mm)')
    a = ap.parse_args()
    global GAP
    if a.gap is not None:
        GAP = a.gap
    import pandas as pd
    import matplotlib.pyplot as plt
    import paper_style as ps
    import gasfit as G
    import gasmodel as GM
    import predict as P
    ps.use()
    T = G.T; WIN = (T >= G.WIN[0]) & (T <= G.WIN[1])
    ns = argparse.Namespace(stacks=a.stacks, gap=GAP, k=0.0, zs_scale=1.0, sat=False, hx=2, hy=8, raw_eta=False,
                            source='air_merged', zs_win_hi=None, bench_template=True)
    G.ARGS = ns; ztab = G.zs_table(a.stacks, ns)

    def data(key, views):
        return [d for d in G.group_data(a.stacks, [key], ns, ztab) if d['view'] in views]

    def fit(Mo, d, comp):
        """t0 and amplitude free; no fitted shaper (par=None = bench template), no ZS correction (zsd=None)"""
        return G.fit_stack(d['t'], d['y'], d['e'], Mo.current(comp, Mo.E(d)), None, None)

    def chi_sum(Mo, ds, comp):
        return sum(fit(Mo, d, comp)[0] for d in ds)

    def shape(Mo, d, comp, t0):
        """the model at a GIVEN time offset, normalised as fit_stack does (plateau window = 1)"""
        s, off = P.shaped(Mo.current(comp, Mo.E(d)), None)
        c = np.interp(d['t'], P.FINE + off + t0, s)
        return c / np.mean(c[(d['t'] >= G.NORM[0]) & (d['t'] <= G.NORM[1])])

    def jk_curves(key, v):
        """leave-one-block-out stacks, normalised as gasfit.stack does"""
        Z = dict(np.load(os.path.join(a.stacks, key + '.npz'))); h = ns.hx if v == 'x' else ns.hy
        S = Z[f'{v}_all_ok_S'].astype(float); N = Z[f'{v}_all_ok_N'].astype(float)
        c = S.shape[1] // 2; S, N = S[:, c - h:c + h + 1], N[:, c - h:c + h + 1]
        nm = (T >= G.NORM[0]) & (T <= G.NORM[1])

        def curve(Sb, Nb):
            y = np.nansum(Sb / np.where(Nb > 0, Nb, np.nan), 0); return y / np.nanmean(y[nm])
        return np.array([curve(S.sum(0) - S[b], N.sum(0) - N[b]) for b in range(S.shape[0])])

    def quality(Mo, d, comp, t0):
        """chi2 / n and rms residual (% of plateau) of one stack: with O2; without O2 (t0, amplitude refitted)."""
        c, n, m, q = fit(Mo, d, comp)
        c0, _, m0, q0 = fit(Mo, d, (comp[0], 0.0))
        rms = lambda mm: float(100 * np.sqrt(np.mean(((d['y'] - mm)[WIN]) ** 2)))
        return dict(chi2=float(c), n=int(n), rms_pct=rms(m), chi2_noO2=float(c0), rms_noO2_pct=rms(m0), t0=float(q[0]))

    def gas_fit(spec, o2_from='others'):
        """water from the drawn column (2D scan, O2 profiled); O2 from the other fields at that water."""
        Mo = G.Model(spec['gas'], 'air_merged', GAP, 0.0); W, A = spec['W'], spec['A']
        dd = data(spec['draw'], spec['views']); od = [d for k in spec['others'] for d in data(k, spec['views'])]
        chi = np.array([[chi_sum(Mo, dd, (w, x)) for x in A] for w in W])
        i, j = np.unravel_index(np.argmin(chi), chi.shape)
        water = parab_min(W, chi.min(1)); a_draw = parab_min(A, chi[i])
        co = np.array([chi_sum(Mo, od, (water, x)) for x in A]); a_oth = parab_min(A, co)
        cj = np.array([chi_sum(Mo, dd, (water, x)) for x in A]) + co; a_joint = parab_min(A, cj)
        per = {k: parab_min(A, np.array([chi_sum(Mo, data(k, spec['views']), (water, x)) for x in A])) for k in [spec['draw']] + spec['others']}
        out = dict(gas=spec['gas'], gap_mm=GAP, views=spec['views'], water=water, o2_drawn_column_only=a_draw * 2095, o2_other_fields=a_oth * 2095,
                   o2_all_fields=a_joint * 2095, o2_per_field={k: v * 2095 for k, v in per.items()},
                   fields_Vcm={k: Mo.E(data(k, 'x')[0]) for k in [spec['draw']] + spec['others']},
                   grid_edge=bool(a_oth >= A[-1] - 1e-9 or water <= W[0] + 1e-9 or water >= W[-1] - 1e-9))
        if not a.no_jackknife:
            # block jackknife (20 time-ordered blocks per run; X and Y of a run lose the same block; runs are independent)
            def jk(keys, comp_of, scan_x, fixed):
                var = 0.0
                for k in keys:
                    reps = {v: jk_curves(k, v) for v in spec['views']}; base = data(k, spec['views'])
                    rest = [d for kk in keys if kk != k for d in data(kk, spec['views'])]
                    crest = np.array([chi_sum(Mo, rest, comp_of(x)) for x in scan_x]) if rest else 0.0
                    est = []
                    for b in range(len(next(iter(reps.values())))):
                        dsb = [dict(d, y=reps[d['view']][b]) for d in base]
                        est.append(parab_min(scan_x, np.array([chi_sum(Mo, dsb, comp_of(x)) for x in scan_x]) + crest))
                    est = np.array(est); nb = len(est); var += (nb - 1) / nb * ((est - est.mean()) ** 2).sum()
                return float(np.sqrt(var))
            sel = lambda X, x0, n: X[max(int(np.argmin(abs(X - x0))) - n, 0):int(np.argmin(abs(X - x0))) + n + 1]
            out['o2_other_fields_jk'] = jk(spec['others'], lambda x: (water, x), sel(A, a_oth, 5), None) * 2095
            out['water_jk'] = jk([spec['draw']], lambda w: (w, a_draw), sel(W, water, 4), None)
            out['o2_drawn_column_only_jk'] = jk([spec['draw']], lambda x: (water, x), sel(A, a_draw, 5), None) * 2095
        return Mo, out

    summary = dict(gap_mm=GAP, electronics='bench template (cloud_basics/results/template_det3_x.json), no fitted shaper',
                   zs_correction='none', panel_c=a.panel_c)
    curves, rows = [], []
    # ---- bench, chamber A, 6-27 drift scan at 700 V (as attach_charge.py), plus the same gas model with no O2
    B = json.load(open(os.path.join(REPO, 'rerun', 'paper1_gas', 'results', 'twov.json')))
    S = B['stacks']['700']; tb = np.array(B['grid_ns'])
    yb, eb, mb = (np.array(S[k], float) for k in ('data', 'err', 'model'))
    cb = dict(name='A', label='A, bench, 248 V/cm', color=ps.color('det3'), t=tb, y=yb, e=eb, m=mb, m0=None, E=B['fields']['700']['E'])
    if not a.no_bench_model:
        Gb = GM.GasGrid('bench', 'air_merged'); Eb = B['fields']['700']['E']
        shift = G.NORM[0] - (t_half(tb[np.isfinite(yb)], yb[np.isfinite(yb)]) + PLAT[0])      # put the column where the beam ones sit
        tt = tb + shift; nrm = np.nanmean(yb[(tt >= G.NORM[0]) & (tt <= G.NORM[1])])
        yy, ee = yb / nrm, np.where(np.isfinite(eb) & (eb > 0), eb, 1e3) / nrm; yy = np.where(np.isfinite(yy), yy, 0.0); ee = np.where(np.isfinite(yb), np.maximum(ee, 0.005), 1e6)

        def bfit(w, air):
            I = P.current_field(lambda e: Gb(w, air, e), Eb, GAP_BENCH, 0.0)
            return G.fit_stack(tt, yy, ee, I, None, None)
        Wb = np.arange(0.6, 1.4001, 0.0125); cw = np.array([bfit(w, 0.0)[0] for w in Wb]); wb = parab_min(Wb, cw)
        c, n, m, q = bfit(wb, 0.0)
        wm = (tt >= G.WIN[0]) & (tt <= G.WIN[1]) & np.isfinite(yb)
        Ab = np.array([0.0, 0.005, 0.01, 0.02, 0.03, 0.04]); ca = np.array([bfit(wb, x)[0] for x in Ab])
        summary['bench'] = dict(chamber='A', E_Vcm=Eb, gap_mm=GAP_BENCH, n_tracks=S['n'], water=wb, chi2=float(c), n=int(wm.sum()),
                                rms_pct=float(100 * np.sqrt(np.mean(((yy - m)[wm]) ** 2))),
                                chi2_vs_o2_ppm={f'{x * 2095:.0f}': float(v) for x, v in zip(Ab, ca)})
        cb['m'] = m * nrm; cb['drawmodel'] = True
    curves.append(cb)
    # ---- beam
    Mcf, fcf = gas_fit(CF4); summary['cf4'] = fcf
    Mco, fco = gas_fit(CO2); summary['co2_x'] = fco
    CO2y = dict(CO2, views='y'); _, fcy = gas_fit(CO2y); summary['co2_y'] = fcy
    if a.panel_c == 'pred96':
        comp_b = (fcf['water'], fcf['o2_drawn_column_only'] / 2095); lab_b = 'gas fit'
    else:
        comp_b = (fcf['water'], fcf['o2_other_fields'] / 2095); lab_b = 'gas model'
    drawn = [('E CF4', 'E at SPS, Ar/CF$_4$ (run 71)', ps.GAS['CF4'], Mcf, CF4['draw'], comp_b, lab_b),
             ('E CO2', 'E at SPS, Ar/CO$_2$ (run 55)', ps.GAS['CO2'], Mco, CO2['draw'], (fco['water'], fco['o2_other_fields'] / 2095), 'gas model')]
    for name, lab, colr, Mo, key, comp, mlab in drawn:
        d = data(key, 'x')[0]
        Q = quality(Mo, d, comp, None); c, n, m, q = fit(Mo, d, comp)
        m0 = shape(Mo, d, (comp[0], 0.0), q[0]) * q[1]
        curves.append(dict(name=name, label=lab, color=colr, t=d['t'], y=d['y'], e=d['e'], m=m, m0=m0, E=d['E'], o2=comp[1] * 2095, mlab=mlab))
        summary.setdefault('drawn', {})[name] = dict(key=key, view='x', E_Vcm=d['E'], water=comp[0], o2_ppm=comp[1] * 2095, **Q)
        # the other view of the same stack, same composition (not drawn)
        if name == 'E CF4':
            dy = data(key, 'y')[0]; summary['drawn'][name + ' (Y view, not drawn)'] = dict(E_Vcm=dy['E'], **quality(Mo, dy, comp, None))
    dy = data(CO2['draw'], 'y')[0]
    summary['drawn']['E CO2 (Y view, not drawn, X-view composition)'] = quality(Mco, dy, drawn[1][5], None)
    summary['drawn']['E CO2 (Y view, not drawn, Y-view composition)'] = dict(water=fcy['water'], o2_ppm=fcy['o2_other_fields'],
                                                                             **quality(Mco, dy, (fcy['water'], fcy['o2_other_fields'] / 2095), None))
    pred = None
    if a.panel_c == 'pred96':
        d = data('run71_raw__raw275', 'x')[0]; c, n, m, q = fit(Mcf, d, comp_b)
        pred = dict(name='E CF4 96', label='E at SPS, Ar/CF$_4$, 96 V/cm', color=ps.GAS['CF4'], t=d['t'], y=d['y'], e=d['e'], m=m,
                    m0=shape(Mcf, d, (comp_b[0], 0.0), q[0]) * q[1], E=d['E'], o2=comp_b[1] * 2095, mlab='prediction')
        summary['drawn']['E CF4 96 V/cm (prediction)'] = dict(E_Vcm=d['E'], water=comp_b[0], o2_ppm=comp_b[1] * 2095, **quality(Mcf, d, comp_b, None))
    for other in ('run71_raw__raw450', 'run71_raw__raw275'):
        for d in data(other, 'xy'):
            summary.setdefault('cf4_other_fields_at_drawn_composition', {})[f"{other.split('__')[1]} {d['view']}"] = dict(E_Vcm=d['E'], **quality(Mcf, d, comp_b, None))
    allc = curves + ([pred] if pred else [])
    for cv in allc:
        th = t_half(cv['t'][np.isfinite(cv['m'])], cv['m'][np.isfinite(cv['m'])]); t = cv['t'] - th
        nm = (t >= PLAT[0]) & (t <= PLAT[1])
        f = np.nanmean(cv['y'][nm]); cv['tt'], cv['yn'], cv['en'] = t, cv['y'] / f, cv['e'] / f
        cv['mn'] = cv['m'] / np.nanmean(cv['m'][nm])
        cv['m0n'] = None if cv['m0'] is None else cv['m0'] / np.nanmean(cv['m0'][nm])
        for i in range(len(t)):
            if np.isfinite(cv['y'][i]):
                rows.append(dict(curve=cv['name'], t_ns=t[i], signal=cv['yn'][i], err=cv['en'][i], model=cv['mn'][i],
                                 model_no_O2=np.nan if cv['m0n'] is None else cv['m0n'][i], E_Vcm=cv['E']))
    fig, axs = ps.fig_for('full', height=2.45, ncols=3, gridspec_kw=dict(width_ratios=[1.25, 1, 1]), sharey=True)
    XL = (-250, 3300)

    def pts(ax, cv, ms=2.4, st=1, z=3):
        k = np.isfinite(cv['yn']) & (cv['tt'] > XL[0]) & (cv['tt'] < XL[1])
        ax.errorbar(cv['tt'][k][::st], cv['yn'][k][::st], yerr=cv['en'][k][::st], fmt='o', ms=ms, lw=0.6, color=cv['color'], zorder=z)
    for cv in curves:
        pts(axs[0], cv, st=2 if cv['name'] == 'A' else 1, z=5 if cv['name'] == 'A' else 3)
    if curves[0].get('drawmodel'):
        cv = curves[0]; k = np.isfinite(cv['mn']) & (cv['tt'] > XL[0]) & (cv['tt'] < 1500)
        axs[0].plot(cv['tt'][k], cv['mn'][k], '-', color=cv['color'], lw=0.9, zorder=4, label='gas model, no O$_2$')
        axs[0].legend(loc='upper right', handlelength=1.4, fontsize=ps.BASE_PT * 0.78)
    for ax, cv in zip(axs[1:], [curves[1], pred or curves[2]]):
        pts(ax, cv)
        ax.plot(cv['tt'], cv['mn'], '-', color=cv['color'], lw=1.3, zorder=4, label=f"{cv['mlab']}, O$_2$ {10 * round(cv['o2'] / 10):.0f} ppm")
        ax.plot(cv['tt'], cv['m0n'], '--', color=ps.INK, lw=1.1, zorder=4, label='same water, no O$_2$')
        ax.legend(loc='upper right', handlelength=1.4, fontsize=ps.BASE_PT * 0.78)
    for ax in axs:
        ax.set_xlim(*XL); ax.set_ylim(-0.1, 1.45); ax.set_xlabel('time after column start (ns)')
    axs[0].set_ylabel('strip-sum signal (plateau = 1)')
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker='o', ls='', color=cv['color'], ms=3.5, label=cv['label']) for cv in curves]
    ps.legend_above(fig, hs, ncol=3)
    ps.panel_labels(axs)
    os.makedirs(a.out, exist_ok=True)
    name = 'attachment_charge' if a.panel_c == 'co2' else 'attachment_charge_pred96'
    ps.save(fig, os.path.join(a.out, name), data=pd.DataFrame(rows))
    json.dump(summary, open(os.path.join(a.out, 'fit_summary.json' if a.panel_c == 'co2' else 'fit_summary_pred96.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == '__main__':
    main()
