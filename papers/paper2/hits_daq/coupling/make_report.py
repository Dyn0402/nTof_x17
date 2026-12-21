#!/usr/bin/env python3
"""make_report.py -- report_coupling/report.html: what capacitive coupling implies and what MX17 chamber A shows.

Reads results/coupling_summary.json, results/coupling_boundary.json, results/coupling_fits/*.json (made by observables.py, profile.py,
boundary.py, fit_kernel.py on the window pickles), so every number in the tables and the verdict text follows the tables.

Detector description changed on 2026-12-14: what this folder still carries
  The text of this script is updated (direct strip-to-strip coupling 0.7-4.7 %, best 2-2.5 %, with the production
  stack-up of board 3498-A; 0.3-4.5 %, best 1-2 % before).
  2026-12-21 (Paper II update WS5): the direct coupling is now READ from the as-built capacitance study,
  docs/detector_spec/stackup_3498A/capacitance/pulse_coupling_esl486.md, rows "production, straddling resistive strips
  floating" (486 um strips over the pad-column borders): 1.1-6.9 % over all R_in, C_in, t_p and 2.9-3.2 % at 300 ohm,
  1000 pF, 230 ns. The 2-2.5 % quoted before was the case of strips centred on the columns, which is not the real board. The generated report_coupling/report.html was rebuilt on 2026-12-16
  (with the resistive strips locked at 486 um on 780 um, which reopens the imaging route). The capacitances are in research_notes/Capacitive coupling in strip
  microTPCs/mechanism_and_scaling.md, and the older copy reports/Capacitive coupling in strip microTPCs.md carries a
  dated banner. Not affected: the fits of kappa, footprint and
  diffusion (data). Ledger: docs/detector_spec/CHANGES_2026-12-14.md in nTof_x17.

Imaging route computed 2026-12-16 (section 4 of the report): imaging_kernel.py reads the comb kernels of the strips as built
(486 on 780 um, MX17_Geant scratchpad/2026-12-16/strip780) on lxplus -> results/coupling_imaging_kernel.json; imaging_phase.py
(desktop, window pickles) -> results/coupling_imaging_phase.json. The strips straddling two columns supply the prompt width
on X (Gaussian-equivalent 0.26-0.34 mm against sigma0 0.32), but not the far-side floor.
"""
import glob
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
#: direct strip-to-strip coupling with the resistive strips as built (pulse_coupling.py on the cap_stack.py runs, 12-17)
CAP_MD = os.path.join(HERE, '..', '..', '..', '..', 'docs', 'detector_spec', 'stackup_3498A', 'capacitance',
                      'pulse_coupling_esl486.md')


def direct_coupling(path=CAP_MD, case='production, straddling resistive strips floating'):
    """(all-range lo, hi, nominal lo, hi [%], lead lo, hi [ns], C_is list [pF]) of the as-built rows of the table."""
    rows = []
    for ln in open(path):
        c = [x.strip() for x in ln.strip().strip('|').split('|')]
        if len(c) >= 10 and c[0].startswith(case):
            rows.append(dict(cis=float(c[1].split(',')[0]), rin=float(c[2]), cin=float(c[3]), tp=float(c[4]),
                             mx=float(c[5].rstrip(' %')), lead=float(c[8])))
    if not rows:
        raise RuntimeError(f'no "{case}" rows in {path}')
    nom = [r['mx'] for r in rows if (r['rin'], r['cin'], r['tp']) == (300.0, 1000.0, 230.0)]
    return (min(r['mx'] for r in rows), max(r['mx'] for r in rows), min(nom), max(nom),
            min(r['lead'] for r in rows), max(r['lead'] for r in rows), sorted({r['cis'] for r in rows}))
OUT = os.path.join(HERE, '..', 'report_coupling')
INK, MUT = '#1f2328', '#6b7280'
C = {'base': '#2a78d6', 'free': '#eb6834', 's033': '#1baf7a'}
M = {'base': 's', 'free': '^', 's033': 'D'}
LAB = {'base': 'no coupling (σ₀ free)', 'free': 'all free', 's033': 'σ₀ = 33 µm, coupling free'}
plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUT, 'axes.labelcolor': INK,
                     'xtick.color': MUT, 'ytick.color': MUT, 'axes.grid': True, 'grid.color': '#e7e7e4', 'grid.linewidth': .6, 'legend.frameon': False, 'figure.dpi': 130})


def f(x, p='.3f'):
    return format(x, p)


def main():
    dc_lo, dc_hi, dc_nlo, dc_nhi, dc_llo, dc_lhi, dc_cis = direct_coupling()
    S = json.load(open(os.path.join(RES, 'coupling_summary.json')))
    B = json.load(open(os.path.join(RES, 'coupling_boundary.json')))
    F = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(os.path.join(RES, 'coupling_fits', '*.json'))}
    os.makedirs(os.path.join(OUT, 'figures'), exist_ok=True)
    st, gr = S['stacks'], S['grid']
    iearly = [gr.index(k) for k in (0, 1, 2, 3)]

    def ratio(v, ph, name, strip, idx=None):
        a, b = st[f'{v}|{ph}|{name}|{strip}']['med'], st[f'{v}|{ph}|{name}|centre']['med']
        return sum(a[i] / b[i] for i in iearly) / 4 if idx is None else a[idx] / b[idx]

    # F1: near and far neighbour against position in strip
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True)
    px = [0.1, 0.3, 0.45]
    for j, v in enumerate('xy'):
        for i, strip in enumerate(('near', 'far')):
            a = ax[i, j]
            for n in ('base', 'free', 's033'):
                a.plot(px, [ratio(v, k, n, strip) for k in range(3)], color=C[n], marker=M[n], ms=5, lw=1.6, label=LAB[n])
            a.plot(px, [ratio(v, k, 'data', strip) for k in range(3)], color=INK, marker='o', ms=6, lw=0, label='data')
            a.set_ylabel(f'{strip} strip / centre')
            a.set_title(f'{v.upper()} view, first four samples', fontsize=10, color=INK)
            a.set_ylim(bottom=0)
    ax[1, 0].set_xlabel('|position in strip| (pitch)')
    ax[1, 1].set_xlabel('|position in strip| (pitch)')
    ax[0, 0].legend(fontsize=8.5, loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'figures', 'phase.png'))
    plt.close(fig)

    # F2: the -2 strip from t0
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    xs = list(range(gr.index(-1), gr.index(9)))
    for j, v in enumerate('xy'):
        a = ax[j]
        for n in ('base', 's033'):
            a.plot([gr[i] for i in xs], [st[f'{v}|1|{n}|far2']['med'][i] for i in xs], color=C[n], marker=M[n], ms=4, lw=1.6, label=LAB[n])
        a.plot([gr[i] for i in xs], [st[f'{v}|1|data|far2']['med'][i] for i in xs], color=INK, marker='o', ms=5, lw=0, label='data')
        a.set_title(f'{v.upper()} view, −2 strip (position in strip 0.2–0.4)', fontsize=10, color=INK)
        a.set_xlabel('samples after t₀ (60 ns)')
        a.set_ylabel('amplitude / centre peak')
    ax[0].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'figures', 'far2.png'))
    plt.close(fig)

    # F3: time shift profile
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1))
    ed = S['xbins']
    xc = [(ed[i] + ed[i + 1]) / 2 for i in range(len(ed) - 1)]
    arms = [('s033', 'coupling + diffusion', C['base'], 'D'), ('s033nok', 'diffusion only', C['free'], '^'), ('s033nodiff', 'coupling only', C['s033'], 's'),
            ('point', 'neither (geometry)', '#eda100', 'v')]
    for j, v in enumerate('xy'):
        a = ax[j]
        for n, l, c, m in arms:
            a.plot(xc, S['profile'][v][n], color=c, marker=m, ms=4, lw=1.5, label=l)
        a.plot(xc, S['profile'][v]['data'], color=INK, marker='o', ms=5, lw=0, label='data')
        a.set_title(f'{v.upper()} view', fontsize=10, color=INK)
        a.set_xlabel('position along track (0 mesh, 1 cathode)')
        a.set_ylabel('hit time − track time (ns)')
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'figures', 'profile.png'))
    plt.close(fig)

    # F4 (2026-12-16): the imaging route with the strips as built (imaging_kernel.py on lxplus, imaging_phase.py)
    IK = json.load(open(os.path.join(RES, 'coupling_imaging_kernel.json')))
    IP = json.load(open(os.path.join(RES, 'coupling_imaging_phase.json')))
    kern = {k.split('_u')[1].split('_')[0]: v for k, v in IK['kernels'].items()}

    def ik(u, arm, fun, sm, view='x'):
        return kern[u]['views'][view][f'{view}|{arm}|funnel{fun}|smear{sm}']
    IMG = [('+390', 'ions_feff02', 0, 'as built, charge over a gap stays', C['base'], 's', '-'),
           ('+390', 'ions_feff02', 1, 'as built, charge over a gap goes to a strip', C['free'], '^', '-'),
           ('+0', 'ions_feff02', 0, 'strips centred on the pads (contrast)', '#8a8f98', 'v', ':')]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1))
    for j, strip in enumerate(('near', 'far')):
        a = ax[j]
        for u_, arm, fun, lab, col, mk, ls in IMG:
            a.plot(px, ik(u_, arm, fun, '0.15')['bins_peak'][strip], color=col, marker=mk, ms=5, lw=1.6, ls=ls, label=lab)
        a.plot(px, [ratio('x', k, 'base', strip) for k in range(3)], color=C['s033'], marker='D', ms=4, lw=1.2, label='fitted Gaussian, σ₀ 0.32 mm')
        a.plot(px, [ratio('x', k, 'data', strip) for k in range(3)], color=INK, marker='o', ms=6, lw=0, label='data')
        a.set_title(f'X view, {strip} strip / centre', fontsize=10, color=INK)
        a.set_xlabel('|position in strip| (pitch)')
        a.set_ylim(bottom=0)
    ax[0].legend(fontsize=7.5, loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'figures', 'imaging.png'))
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.3))
    a = ax[0]
    for arm, lab, col in (('ions_feff02|funnel0', 'gap charge stays', C['base']), ('ions_feff02|funnel1', 'gap charge to a strip', C['free'])):
        cu = IP['u_fit'][arm]
        a.plot(cu['curve_cos'], cu['curve_sin'], color=col, lw=1.4, label=f'prediction, {lab}')
        for uu in (0, 100, 200, 300, 390, -200):
            i = cu['curve_u'].index(float(uu))
            a.plot(cu['curve_cos'][i], cu['curve_sin'][i], 'o', color=col, ms=3)
            if arm.endswith('0'):
                a.annotate(f'{uu:+d}', (cu['curve_cos'][i], cu['curve_sin'][i]), fontsize=7, color=MUT, xytext=(3, 3), textcoords='offset points')
    bp = IP['by_position']['x']
    a.errorbar([b['cos1'] for b in bp], [b['sin1'] for b in bp], xerr=[b['err'] for b in bp], yerr=[b['err'] for b in bp], fmt='o', color=INK, ms=4,
               label='data X, six position bins')
    for b in (bp[0], bp[-1]):
        a.annotate(f"{(b['lo'] + b['hi']) / 2:.0f} mm", (b['cos1'], b['sin1']), fontsize=7.5, color=INK, xytext=(4, -9), textcoords='offset points')
    dy = IP['data']['y']
    a.errorbar([dy['cos1']], [dy['sin1']], xerr=[dy['err']], yerr=[dy['err']], fmt='s', color='#eda100', ms=5, label='data Y (all)')
    a.axhline(0, color=MUT, lw=.6)
    a.axvline(0, color=MUT, lw=.6)
    a.set_xlabel('⟨cos 2πφ⟩ (+: centroids at strip centres)')
    a.set_ylabel('⟨sin 2πφ⟩')
    a.set_title('0.78 mm term of the mesh-end centroid', fontsize=10, color=INK)
    a.legend(fontsize=7, loc='lower left')
    a = ax[1]
    for arm, lab, col, mk in (('ions_feff02|funnel0', 'gap charge stays', C['base'], 's'), ('ions_feff02|funnel1', 'gap charge to a strip', C['free'], '^')):
        bb = IP['u_fit'][arm]['bins']
        a.plot([(b['lo'] + b['hi']) / 2 for b in bb], [b['u_complex'] for b in bb], color=col, marker=mk, ms=5, lw=1.4, label=lab)
    a.axhline(390, color=MUT, lw=.8, ls=':')
    a.text(30, 375, 'photos: gaps over pad centres (u = 390)', fontsize=7.5, color=MUT)
    a.set_xlabel('strip position on chamber A (mm)')
    a.set_ylabel('offset u that matches (µm)')
    a.set_title('Registration implied by the phase', fontsize=10, color=INK)
    a.set_ylim(0, 420)
    a.legend(fontsize=7.5, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'figures', 'imaging_phase.png'))
    plt.close(fig)

    def img(u_, arm='ions_feff02', fun=0, sm='0'):
        return ik(u_, arm, fun, sm)
    sig_lo = min(img('+390', a_, 0)['fit_gauss']['sigma'] for a_ in ('no_ions', 'ions_feff02', 'ions'))
    sig_hi = max(img('+390', a_, 0)['fit_gauss']['sigma'] for a_ in ('no_ions', 'ions_feff02', 'ions'))
    sig_fu = [img('+390', a_, 1)['fit_gauss']['sigma'] for a_ in ('no_ions', 'ions')]
    sig_u0 = img('+0')['fit_gauss']['sigma']
    sig_reg = [img(u_)['fit_gauss']['sigma'] for u_ in ('+200', '+300', '+390')]
    k1free = max(abs(img('+390', a_, f_)['fit_free']['k1']) for a_ in ('no_ions', 'ions_feff02', 'ions') for f_ in (0, 1))
    st390 = kern['+390']['views']['x']['static']
    sh = {u_: img(u_, sm='0.15')['share1_peak'] for u_ in ('+390', '+300', '+200', '+0')}
    sh_ions = img('+390', 'ions', 0, '0.15')['share1_peak']
    farimg = [img('+390', a_, f_, '0.15')['bins_peak']['far'][2] for a_ in ('no_ions', 'ions_feff02', 'ions') for f_ in (0, 1)]
    f2img = max(abs(v) for a_ in ('no_ions', 'ions_feff02', 'ions') for f_ in (0, 1) for v in img('+390', a_, f_, '0.15')['bins_peak']['far2'])
    dnear = [ratio('x', k, 'data', 'near') for k in range(3)]
    dfar = [ratio('x', k, 'data', 'far') for k in range(3)]
    i0 = img('+390', sm='0.15')['bins_peak']
    i1 = img('+390', fun=1, sm='0.15')['bins_peak']
    ufit = {a_: [b['u_complex'] for b in IP['u_fit'][a_]['bins']] for a_ in ('ions_feff02|funnel0', 'ions_feff02|funnel1', 'ions|funnel0')}
    amp = [b['amp_ratio'] for b in IP['u_fit']['ions_feff02|funnel0']['bins']]
    ypred = [h['cos1'] for k, h in IP['predicted'].items() if '|y|' in k]

    u = S['uratio']
    pts = {v: dict(point=u[v]['point'], full=u[v]['s033'], nok=u[v]['s033nok'], nod=u[v]['s033nodiff'], data=u[v]['data'], pas=u[v]['pass'], base=u[v]['base'], free=u[v]['free'], freenok=u[v]['freenok']) for v in 'xy'}

    def fitrow(name, label, v):
        r = F[f'{name}_{v}']
        p = r['params']
        d = r['mean_ln_chi2'] - F[f'base_{v}']['mean_ln_chi2']
        return f'<tr><td>{label}</td><td>{f(d, "+.3f")}</td><td>{f(p["sigma"], ".3f")}</td><td>{f(p["Dp"], ".4f")}</td><td>{f(p["k1"], ".3f")}</td><td>{f(p["k2"], ".3f")}</td></tr>'

    def bd(v):
        i, j1, j2 = B[f'{v}|False|False'], B[f'{v}|False|True'], B[f'{v}|True|False']
        w1, w2 = 1 / j1['r2e'] ** 2, 1 / j2['r2e'] ** 2
        m = (w1 * j1['r2'] + w2 * j2['r2']) / (w1 + w2)
        e = (w1 + w2) ** -0.5
        return i, j1, j2, m, e

    def closure(key, v):
        r = F[key + '_' + v]
        return r
    html = ['<!doctype html><meta charset="utf-8"><title>Capacitive coupling on MX17</title><style>'
            'body{font:15px/1.5 system-ui,sans-serif;max-width:880px;margin:24px auto;padding:0 16px;color:#1f2328;background:#fcfcfb}'
            'table{border-collapse:collapse;font-size:13.5px;margin:12px 0;width:100%}th,td{border-bottom:1px solid #e3e3df;padding:4px 7px;text-align:left;vertical-align:top}'
            'img{max-width:100%}.cap{color:#6b7280;font-size:13px}.v{background:#eef3fa;border-left:4px solid #2a78d6;padding:10px 14px;margin:14px 0}h2{margin-top:30px}</style>']
    A = html.append
    A('<h1>Capacitive coupling and the micro-TPC bias on MX17</h1><p class="cap">Chamber A (det3), bench cosmics, Runs 1 and 2, existing waveforms. Code: <code>papers/paper2/hits_daq/coupling/</code>. Literature: <code>reports/Capacitive coupling in strip microTPCs.md</code>.</p>')
    A(f'''<div class="v"><b>Verdict.</b> A pure capacitive replacement for σ₀ does not describe chamber A, but same-time sharing is a large part of the compression, and part of it behaves like coupling.
<ul><li><b>Removing σ₀ works less well than it first looks.</b> With σ₀ at 33 µm the fit asks for k₁ = {f(F["s033_x"]["params"]["k1"], ".2f")} (X) and {f(F["s033_y"]["params"]["k1"], ".2f")} (Y). But data generated with <i>no</i> coupling, only the 0.3 mm Gaussian, gives k₁ = {f(F["inj_basetos033_x"]["params"]["k1"], ".2f")} and {f(F["inj_basetos033_y"]["params"]["k1"], ".2f")} in the same fit, so most of that number is a Gaussian in another language.</li>
<li><b>Position-in-strip dependence rejects pure coupling.</b> It predicts a far neighbour fixed near 0.13; the data are 0.07–0.09 on X, and on the near side the pure-coupling fit is too low by 30 % at the strip centre.</li>
<li><b>A flat floor is still there</b>: the X far neighbour stays at 0.07–0.09 where a Gaussian falls to 0.04. That caps a same-time nearest-neighbour term at about 7 % on X and 9 % on Y, with a smooth width of about 0.25 mm still needed on X.</li>
<li><b>Same-time sharing matters for the bias.</b> With σ₀ removed, X compression goes from {f(pts["x"]["point"], ".3f")} (geometry) to {f(pts["x"]["nok"], ".3f")} with diffusion only, {f(pts["x"]["nod"], ".3f")} with coupling only, and {f(pts["x"]["full"], ".3f")} with both (data {f(pts["x"]["data"], ".3f")}): equal shares on X. It is not negligible, and our text must not say so.</li>
<li><b>The −2 strip is mostly electronics.</b> It reads {f(bd("x")[0]["r2"]*100, ".1f")} % (X) within one chip and {f(bd("x")[3]*100, ".1f")} ± {f(bd("x")[4]*100, ".1f")} % when the strip sits across a chip or connector boundary.</li></ul>
<b>What the imaging route supplies (computed 2026-12-16, section 4).</b> The resistive strips are 486 µm wide on the 780 µm pad pitch, with the gaps over the pad centres (microscope photos, adopted 2026-12-16). Every resistive strip therefore lies over the boundary between two pad columns. Charge that lands on a strip is shared about equally between these two columns, at the same time and with the same sign. On X this acts as a prompt footprint equivalent to a Gaussian of {f(sig_lo, ".2f")}–{f(sig_hi, ".2f")} mm, against the fitted σ₀ of {f(F["base_x"]["params"]["sigma"], ".2f")} mm. With the strips centred on the pads it would be {f(sig_u0, ".2f")} mm. So the registration of the resistive strips can supply the whole prompt width on X. It does not supply the far-side floor. At the strip edge the far neighbour receives at most {f(max(farimg), ".3f")} of the centre, where the data show {f(dfar[2], ".3f")}. The −2 strip receives nothing ({f(f2img * 100, ".2f")} % or less). Direct strip-to-strip capacitance, with the resistive strips as built over the column borders, gives about {f(dc_nlo, ".1f")}–{f(dc_nhi, ".1f")} % of the main peak (range {f(dc_lo, ".1f")}–{f(dc_hi, ".1f")} % over the assumed DREAM input), and this pulse is derivative-shaped and leads the main pulse. So the floor of about 7 % and the −2 strip still have no calculated origin.</div>''')

    A(f'''<h2>1. What "capacitive coupling" physically is</h2>
<p>The phrase covers separate mechanisms. They differ in time structure, in net charge and in what sets their size, and a citation for one does not support another.</p>
<table><tr><th>Mechanism</th><th>Physics</th><th>Time on the neighbour</th><th>Net charge</th><th>Estimate for MX17</th></tr>
<tr><td>Direct capacitance between amplifier-fed strips (combs)</td><td>A real charge pulse on strip 0 drives C_is into the neighbour's input. A charge-sensitive amplifier is close to a virtual ground, so the transferred charge flows back: Z<sub>in</sub> ≈ R<sub>in</sub> + 1/(sC<sub>in</sub>), neighbour = k<sub>HF</sub>·transient + k<sub>LF</sub>, k<sub>HF</sub> ≈ C<sub>is</sub>/C<sub>node</sub>, k<sub>LF</sub> ≈ C<sub>is</sub>/(C<sub>in</sub> + C<sub>node</sub>)</td><td>Prompt, derivative-like, leading the main peak by {dc_llo:.0f}–{dc_lhi:.0f} ns</td><td>Small</td><td>{f(dc_lo, ".1f")}–{f(dc_hi, ".1f")} %, {f(dc_nlo, ".1f")}–{f(dc_nhi, ".1f")} % at R<sub>in</sub> 300 Ω, C<sub>in</sub> 1000 pF, 230 ns peaking, with the resistive strips as built (486 µm over the pad-column borders: C<sub>is</sub> {dc_cis[0]:.1f}–{dc_cis[-1]:.1f} pF to one neighbour; docs/detector_spec/stackup_3498A/capacitance, 2026-12-17). With the strips centred on the columns, which is not the real board, it would be 0.7–4.7 %, best 2–2.5 %. DREAM R<sub>in</sub>, C<sub>in</sub> assumed</td></tr>
<tr><td>Charge on a floating electrode imaged onto several strips</td><td>Charge on a resistive strip has no amplifier of its own. It images on the pads below in the ratio of the capacitances. This is the route of the LMU LTspice models (0.25–0.29 q)</td><td>Same time, same shape: a true scaled copy</td><td>Non-zero</td><td>Computed 2026-12-16 for the strips as built (486 µm on the 780 µm pad pitch, gaps over the pad centres; section 4). Charge on a strip images {f(st390["image_on_columns_t0"]["0"], ".3f")} and {f(st390["image_on_columns_t0"]["-1"], ".3f")} on the two columns under it at once, and {f(st390["image_on_columns_200ns"]["0"], ".3f")} on each after 200 ns: 1:1, same sign. Charge over a gap images {f(st390["deposit_on_pad_centre"]["0"], ".3f")} on its own column and {f(st390["deposit_on_pad_centre"]["1"], ".4f")} ({f(st390["deposit_on_pad_centre"]["1"] / st390["deposit_on_pad_centre"]["0"] * 100, ".1f")} %) on each neighbour. The second neighbour gets {f(st390["image_on_columns_200ns"]["1"] / st390["image_on_columns_200ns"]["0"] * 100, ".2f")} %. As a footprint: Gaussian-equivalent {f(sig_lo, ".2f")}–{f(sig_hi, ".2f")} mm on X, and no part that behaves as a fixed coupling (k₁ below {max(k1free, 0.001):.3f})</td></tr>
<tr><td>Weighting-field induction on non-collecting strips</td><td>Shockley–Ramo: signal while the charge moves, returning to zero unless electrons land there</td><td>Bipolar, ends when charge arrives</td><td>Zero</td><td>≈ 0 after shaping</td></tr>
<tr><td>RC spreading along resistive strips (Y view)</td><td>Charge moves along the strip with diffusion constant 1/(R□c′)</td><td>Delayed, longer with distance</td><td>Non-zero</td><td>Already in the model (rc_D_y)</td></tr>
<tr><td>Front-end or connector cross-talk</td><td>Mutual capacitance in the ASIC or flex</td><td>Same time, or derivative</td><td>Depends on path</td><td>Unknown; no DREAM measurement found. Measured here at chip boundaries</td></tr></table>
<h2>2. What a coupling does to a track</h2>
<p>Take a same-time copy, S<sub>i</sub>(t) → S<sub>i</sub>(t) + κ[S<sub>i−1</sub>(t) + S<sub>i+1</sub>(t)]. On an inclined track the strip i's neighbours are one earlier and one later by Δt = pitch/w.</p>
<ul><li><b>Interior strips:</b> both neighbours contribute. A leading-edge time moves earlier by the same amount on every interior strip, so the interior ladder stays straight: its slope is not changed to first order.</li>
<li><b>Track ends:</b> the end strip has a neighbour only on one side, and the strip beyond the end receives only a copy of it, at the neighbour's time (the "ghost hit"). Ends and ghosts rotate the fitted line. This is why the effect is an end effect, why it shrinks with the number of strips (roughly 1/N² in slope, the form Bortfeldt's curve follows) and why cutting edge strips helps.</li>
<li><b>Diffusion</b> behaves differently: charge from a range of depths reaches a strip, and the spread grows with depth, so it can also act on the interior. Both act one-sidedly at the ends. So the angle dependence alone cannot tell them apart, as the literature review found; depth and position-in-strip can.</li></ul>''')

    A(f'''<h2>3. What we would have to see, and what we see</h2>
<table><tr><th>If coupling is present, then…</th><th>Observed</th><th>Reading</th></tr>
<tr><td>A neighbour signal that starts with the centre strip at t₀, with no delay</td><td>Yes: −1 and −2 rise with the centre from the first sample</td><td>Agrees, but a same-time footprint gives this too</td></tr>
<tr><td>A neighbour ratio independent of where the charge lands in the strip</td><td>X far neighbour 0.07–0.09, flat from phase 0.2 (Gaussian falls to 0.04). Injecting position error does not produce it</td><td>A floor exists, capped at ~7 % (X), ~9 % (Y). Near the strip centre the data are below every model</td></tr>
<tr><td>Neighbour at the near side set by the coupling alone at σ₀ → 0</td><td>Near strip 0.23 at the centre against 0.16 for pure coupling (X)</td><td>Pure coupling rejected; a smooth width is needed</td></tr>
<tr><td>Reach: ±2 only as κ²</td><td>−2 carries 1.3–1.7 %, in both runs and views, and −3, −4 ≈ 0.1 %</td><td>Above κ² for κ near 0.06, but see the next row</td></tr>
<tr><td>Board coupling survives across an ASIC/connector boundary; electronics does not</td><td>X −2: {f(bd("x")[0]["r2"]*100, ".2f")} ± {f(bd("x")[0]["r2e"]*100, ".2f")} % inside a chip, {f(bd("x")[3]*100, ".2f")} ± {f(bd("x")[4]*100, ".2f")} % across. Y: {f(bd("y")[0]["r2"]*100, ".2f")} ± {f(bd("y")[0]["r2e"]*100, ".2f")} % against {f(bd("y")[3]*100, ".2f")} ± {f(bd("y")[4]*100, ".2f")} %. The −1 strip changes little</td><td>The −2 signal is mostly front-end or connector. −1 is mostly on the board</td></tr>
<tr><td>Derivative-shaped neighbour (direct C into a charge amplifier)</td><td>χ² is minimal at zero derivative amplitude, both views</td><td>Not requested above a few % per sample; 60 ns sampling limits sensitivity</td></tr>
<tr><td>Imaging from the resistive strips: charge pinned to the strip grid</td><td>No 0.80 mm periodicity in first-sample centroids (Rayleigh Z 2.5 X, 1.4 Y), and no 31.2 mm beat in the near share. At 0.78 mm: 281 (X) and 152 (Y). The phase of the 0.78 mm term (2026-12-16): on Y ⟨cos 2πφ⟩ = {f(IP["data"]["y"]["cos1"], "+.3f")} ± {f(IP["data"]["y"]["err"], ".3f")} and ⟨sin⟩ = {f(IP["data"]["y"]["sin1"], "+.3f")}, the same everywhere on the chamber. On X the term turns with position, from ({f(IP["by_position"]["x"][0]["cos1"], "+.2f")}, {f(IP["by_position"]["x"][0]["sin1"], "+.2f")}) at 60 mm to ({f(IP["by_position"]["x"][-1]["cos1"], "+.2f")}, {f(IP["by_position"]["x"][-1]["sin1"], "+.2f")}) at 340 mm</td><td>Y agrees with the prediction for any registration (+{f(min(ypred), ".2f")} to +{f(max(ypred), ".2f")}): the Y view runs along the strips and cannot see their position. On X the centroids are pinned to the resistive strips, and the registration changes across chamber A (section 4)</td></tr>
<tr><td>Linearity: fixed ratio at every amplitude</td><td>−2 flat (1.1–1.4 % X, 1.6–1.8 % Y across five charge quintiles); −1 falls from 8.2 % to 5.4 % (X)</td><td>−2 agrees. The −1 trend is not explained by a fixed ratio; not understood</td></tr>
<tr><td>Correlated noise between neighbours</td><td>Not measurable: the window tables keep 9–12 strips around the track and too few quiet samples</td><td>Stated limitation</td></tr></table>
<img src="figures/phase.png" alt="neighbour against position in strip"><p class="cap">Neighbour/centre at the first four samples against position in strip, near-normal tracks, Runs 1+2. Pure coupling (green) is too low on the near side and flat at too high a level on the far side; no coupling (blue) falls too fast on the far side.</p>
<img src="figures/far2.png" alt="−2 strip"><p class="cap">The −2 strip rises with the centre strip. The same-time term with k₂ follows it; the pass model has almost none.</p>''')


    def row(lab, sig, k1, nb, fb, shr):
        return (f'<tr><td>{lab}</td><td>{sig}</td><td>{k1}</td><td>' + ' / '.join(f(v, '.2f') for v in nb) + '</td><td>'
                + ' / '.join(f(v, '.3f') for v in fb) + f'</td><td>{shr}</td></tr>')
    rows = [row('Data, chamber A', f'fit: {f(F["base_x"]["params"]["sigma"], ".2f")}', f'{f(F["free_x"]["params"]["k1"], ".3f")} with σ₀ {f(F["free_x"]["params"]["sigma"], ".2f")}', dnear, dfar, '0.50 ± 0.02 (Paper III)'),
            row('Fitted Gaussian, no coupling', f(F["base_x"]["params"]["sigma"], ".2f"), '0', [ratio('x', k, 'base', 'near') for k in range(3)], [ratio('x', k, 'base', 'far') for k in range(3)], '–')]
    for u_, arm, fun, lab in (('+390', 'ions_feff02', 0, 'Imaging as built, charge over a gap stays'), ('+390', 'ions_feff02', 1, 'Imaging as built, charge over a gap goes to a strip'),
                              ('+390', 'ions', 0, 'Imaging as built, f_ion 0.91, gap charge stays'), ('+300', 'ions_feff02', 0, 'Strips offset by 300 µm, gap charge stays'),
                              ('+200', 'ions_feff02', 0, 'Strips offset by 200 µm, gap charge stays'), ('+0', 'ions_feff02', 0, 'Strips centred on the pads (contrast)')):
        r0, r15 = img(u_, arm, fun), img(u_, arm, fun, '0.15')
        rows.append(row(lab, f(r0['fit_gauss']['sigma'], '.2f'), f(r0['fit_free']['k1'], '.3f'), r15['bins_peak']['near'], r15['bins_peak']['far'], f(r15['share1_peak'], '.2f')))
    ub = IP['u_fit']['ions_feff02|funnel0']['bins']
    urows = ''.join(f'<tr><td>{b["lo"]:.0f}–{b["hi"]:.0f}</td><td>{IP["by_position"]["x"][i]["cos1"]:+.3f}</td><td>{IP["by_position"]["x"][i]["sin1"]:+.3f}</td>'
                    f'<td>±{IP["by_position"]["x"][i]["err"]:.3f}</td><td>{b["u_complex"]:.0f}</td><td>{IP["u_fit"]["ions_feff02|funnel1"]["bins"][i]["u_complex"]:.0f}</td>'
                    f'<td>{b["amp_ratio"]:.1f}</td></tr>' for i, b in enumerate(ub))
    A(f'''<h2>4. The imaging route with the strips as built (added 2026-12-16)</h2>
<p>Until 2026-12-16 we believed that the resistive strips were 550 µm wide on an 800 µm pitch. Their position relative to the pads would then beat with a 31.2 mm period. We saw no such beat, and this closed the imaging route. The microscope photos give strips 486 µm wide on the 780 µm pad pitch, with the gaps over the pad centres. Every strip then lies over the boundary between two pad columns, everywhere on the board, and no beat is expected. We therefore computed the route again.</p>
<p><b>How we computed it.</b> We use the comb response kernels that MX17_Geant solves for the print as built (production insulator of 53 µm, 4 MΩ/□, scratchpad/2026-12-16/strip780). A kernel gives the charge induced on each X column by a unit charge put on the resistive layer, while that charge relaxes along its strip. We call u the offset of the pad centre from the strip centre: u = 390 µm puts the gaps over the pad centres. We average the kernel over y across one comb period, add the ion transit as the digitizer does (f<sub>ion</sub> 0.91, the working value 0.2, or 0, spread over 340 ns), shape it with CR-RC² at a 180 ns peaking time, and read the ratios at the peak of the channel under the charge. We do not know what happens to charge that lands over a gap. We therefore show both limits: it stays where it lands, or it moves to the nearer strip. For the comparison with the data we smear the landing point by 0.15 mm. A Gaussian footprint of 0.32 mm with this smear reproduces the stack of the fitted Gaussian arm of section 3 to within 0.03, so the smear stands for the drift diffusion of the first samples. The kernels are 1.3 GB each and were read on lxplus (<code>imaging_kernel.py</code>).</p>
<p><b>Which channels, with what sign and size.</b> A charge put at the centre of a strip sits over the boundary between two columns. It images {f(st390["image_on_columns_t0"]["0"], ".3f")} on each of them at once, and {f(st390["image_on_columns_200ns"]["0"], ".3f")} on each after 200 ns, when it has spread over the strip. The two channels see the same sign at the same time. A charge over a gap, at a pad centre, images {f(st390["deposit_on_pad_centre"]["0"], ".3f")} on its own column and {f(st390["deposit_on_pad_centre"]["1"] / st390["deposit_on_pad_centre"]["0"] * 100, ".1f")} % of that on each neighbour. The second neighbour receives less than 0.1 %, with a negative sign. So the imaging couples exactly two channels: the two columns under the strip that carries the charge. The column on the other side of a gap receives almost nothing.</p>
<table><tr><th>X view</th><th>Gaussian-equivalent width (mm)</th><th>k₁ with the width free</th><th>near / centre, |position| 0.1 / 0.3 / 0.45</th><th>far / centre</th><th>(W₋₁ + W₊₁)/W₀</th></tr>{''.join(rows)}</table>
<p class="cap">Width and k₁: fit of the predicted footprint, with no diffusion, by the same-time kernel of <code>fit_kernel.py</code>. Ratios and the share: with the 0.15 mm smear, at the peak of the centre channel, f<sub>ion</sub> 0.2 unless stated. The data ratios are the first four samples of section 3. The share of the data is the mesh-end value of Paper III, whose metallic arm gives 0.27.</p>
<p><b>What the table shows.</b> With the strips as built, the imaging gives a footprint {f(sig_lo, ".2f")}–{f(sig_hi, ".2f")} mm wide on X if the gap charge stays, and {f(min(sig_fu), ".2f")}–{f(max(sig_fu), ".2f")} mm if it goes to a strip. The fitted σ₀ is {f(F["base_x"]["params"]["sigma"], ".2f")} mm. Strips centred on the pads would give {f(sig_u0, ".2f")} mm, which is the static induction through the insulator. So the registration of the resistive strips can supply the whole prompt width on X. The near-side ratios agree with the data in the two outer bins ({f(i0["near"][1], ".2f")} and {f(i0["near"][2], ".2f")} against {f(dnear[1], ".2f")} and {f(dnear[2], ".2f")}). In the central bin the two gap limits bracket the data ({f(i0["near"][0], ".2f")} and {f(i1["near"][0], ".2f")} against {f(dnear[0], ".2f")}). The predicted share of the two neighbours, {f(sh["+390"], ".2f")} ({f(sh_ions, ".2f")} with f<sub>ion</sub> 0.91), agrees with the measured 0.50, and the contrast case gives the metallic value. However, the imaging footprint has no part that acts as a fixed coupling: with the width free, the fit gives k₁ below {max(k1free, 0.001):.3f} in every case. At the strip edge the far neighbour receives {f(min(farimg), ".3f")}–{f(max(farimg), ".3f")} of the centre, where the data show {f(dfar[2], ".3f")}. So the imaging explains the near-side sharing, and with it σ₀ on X. It does not explain the flat far-side floor of 6–7 %, and it gives nothing on the −2 strip.</p>
<img src="figures/imaging.png" alt="imaging prediction against the data"><p class="cap">Near and far neighbour over the centre against the position in the strip, X view, chamber A, first four samples (data, black) and the imaging prediction with the strips as built, for the two limits of the gap charge (blue, orange) and for strips centred on the pads (grey). Green: the fitted Gaussian of 0.32 mm with the same diffusion.</p>
<p><b>The phase of the 0.78 mm term.</b> The strips are on the pad pitch, so charge pinned to them would show as a 0.78 mm term in the mesh-end centroids, where the readout non-linearity also shows. The two pull the centroids to different places. Here φ is the position of the centroid in the readout strip, in pitches. A narrow footprint read by discrete readout strips pulls the centroid to the centre of a readout strip, so ⟨cos 2πφ⟩ is positive. Charge pinned to resistive strips that lie over the boundaries between readout strips pulls it to a boundary, so ⟨cos 2πφ⟩ is negative. An offset between 0 and 390 µm gives a sine term as well. The Y view runs along the resistive strips, so its term cannot depend on the registration. It is +{f(IP["data"]["y"]["cos1"], ".3f")} ± {f(IP["data"]["y"]["err"], ".3f")} in the data, the same in every position bin, against +{f(min(ypred), ".2f")} to +{f(max(ypred), ".2f")} predicted. On X the term turns with the position on the chamber. The table gives it in six bins of strip position (Runs 1 and 2 together; the two runs agree within 0.01).</p>
<table><tr><th>X strip position (mm)</th><th>⟨cos 2πφ⟩</th><th>⟨sin 2πφ⟩</th><th>error</th><th>u that matches, gap charge stays (µm)</th><th>u, gap charge to a strip (µm)</th><th>data / prediction, amplitude</th></tr>{urows}</table>
<p>A uniform registration cannot make the term turn. So the X centroids are pinned to the resistive strips, and the registration changes across chamber A. In the model the offset falls from about {f(ufit["ions_feff02|funnel0"][0], ".0f")} µm at the low end to about {f(ufit["ions_feff02|funnel0"][-1], ".0f")} µm at the high end (gap charge to a strip: {f(ufit["ions_feff02|funnel1"][0], ".0f")} to {f(ufit["ions_feff02|funnel1"][-1], ".0f")} µm). This agrees in kind with the X-asymmetry study (<code>rerun/paper1_gap/xasym_registration</code>), whose fit also needs the offset to change across the board, by about 390 µm on A. We fix only |u|: the sign of u depends on the orientation of the solver frame against the strip map, which we have not pinned. The amplitude of the X term is {f(min(amp), ".1f")}–{f(max(amp), ".1f")} times the prediction with the gap charge staying, so the pinning is stronger than that limit predicts. The photos show the gap within 25 µm of the pad centre (u ≈ 390 µm) at the three places where it can be seen. This is in tension with the 200–340 µm found here, unless the photos lie at the low end of the board.</p>
<img src="figures/imaging_phase.png" alt="phase of the 0.78 mm term"><p class="cap">Left: the 0.78 mm term of the mesh-end centroid on X in six position bins (black), on Y over the whole chamber (yellow), and the prediction as a function of the offset u (labels in µm; f<sub>ion</sub> 0.2, 0.15 mm smear). Right: the offset that matches each X bin, for the two limits of the gap charge.</p>
<p><b>What this changes.</b> The prompt width on X now has a physical origin: charge on resistive strips that straddle two pad columns. It predicts that σ₀ on X follows the registration, from {f(sig_reg[0], ".2f")} mm at u = 200 µm to {f(sig_reg[2], ".2f")} mm at u = 390 µm, so σ₀ on X should vary across chamber A. The existing tracks can test this by fitting σ₀ in position bins. The far-side floor and the −2 strip are untouched by this result.</p>''')
    x, y = F, F
    A(f'''<h2>5. Removing σ₀: joint fits</h2>
<p>All planes share σ₀, D<sub>p</sub>, RC (Y) and same-shape k₁, k₂; charge per plane by NNLS; track at the pass values; 2,000 planes per view. Mean ln χ² relative to the no-coupling fit. Parity halves give k₁ {f(F["s033_p0_x"]["params"]["k1"])}/{f(F["s033_p1_x"]["params"]["k1"])} (X), {f(F["s033_p0_y"]["params"]["k1"])}/{f(F["s033_p1_y"]["params"]["k1"])} (Y).</p>
<table><tr><th>X view</th><th>Δ mean ln χ²</th><th>σ₀ (mm)</th><th>D<sub>p</sub></th><th>k₁</th><th>k₂</th></tr>{fitrow("base","no coupling","x")}{fitrow("free","all free","x")}{fitrow("s070","σ₀ 0.07","x")}{fitrow("s033","σ₀ 0.033","x")}{fitrow("s033_nok2","σ₀ 0.033, k₂ = 0","x")}</table>
<table><tr><th>Y view</th><th>Δ mean ln χ²</th><th>σ₀ (mm)</th><th>D<sub>p</sub></th><th>k₁</th><th>k₂</th></tr>{fitrow("base","no coupling","y")}{fitrow("free","all free","y")}{fitrow("s070","σ₀ 0.07","y")}{fitrow("s033","σ₀ 0.033","y")}{fitrow("s033_nok2","σ₀ 0.033, k₂ = 0","y")}</table>
<p>D<sub>p</sub> falls to 0.018–0.020 from 0.023 once the kernel is freed, which matters because σ₀ and D<sub>p</sub> trade. χ²/dof is about 66, so these are preferences, not significances.</p>
<h3>Closure: what does the fit return on known data?</h3>
<table><tr><th>Generated with</th><th>Fitted with</th><th>Result</th><th>Mean ln χ²</th></tr>
<tr><td>X: no coupling, σ₀ 0.318</td><td>σ₀ = 33 µm, k free</td><td>k₁ = {f(F["inj_basetos033_x"]["params"]["k1"])}, k₂ = {f(abs(F["inj_basetos033_x"]["params"]["k2"]))}</td><td>{f(F["inj_basetos033_x"]["mean_ln_chi2"], ".2f")}</td></tr>
<tr><td>X: no coupling, σ₀ 0.318</td><td>everything free</td><td>recovers σ₀ {f(F["inj_basetofree_x"]["params"]["sigma"])}, k₁ {f(F["inj_basetofree_x"]["params"]["k1"])}</td><td>{f(F["inj_basetofree_x"]["mean_ln_chi2"], ".2f")}</td></tr>
<tr><td>X: σ₀ 33 µm, k₁ 0.131, k₂ 0.010</td><td>the same form</td><td>k₁ {f(F["inj_s033tos033_x"]["params"]["k1"])}, k₂ {f(F["inj_s033tos033_x"]["params"]["k2"])}</td><td>{f(F["inj_s033tos033_x"]["mean_ln_chi2"], ".2f")}</td></tr>
<tr><td>X: σ₀ 33 µm, k₁ 0.131, k₂ 0.010</td><td>no coupling</td><td>σ₀ {f(F["inj_s033tobase_x"]["params"]["sigma"])}</td><td>{f(F["inj_s033tobase_x"]["mean_ln_chi2"], ".2f")}</td></tr>
<tr><td>X: σ₀ 33 µm, k₁ 0.131, k₂ 0.010</td><td>everything free</td><td>recovers σ₀ {f(F["inj_s033tofree_x"]["params"]["sigma"])}, k₁ {f(F["inj_s033tofree_x"]["params"]["k1"])}</td><td>{f(F["inj_s033tofree_x"]["mean_ln_chi2"], ".2f")}</td></tr></table>
<p>The fit recovers truth, and with white noise the two forms differ by 1.7–2.4 in mean ln χ². In the data they differ by 0.01–0.07, because model error sets the χ². So the χ² cannot separate them on real data; only the shape tests in section 3 can. That is why fitted k₁ on its own is not evidence.</p>
<h2>6. Where along the track the hit time moves</h2>
<img src="figures/profile.png" alt="time shift along the track"><p class="cap">Median hit time relative to the track, 0.1 &lt; |tan| &lt; 0.45, Run 1, relative to mid-track. All arms use σ₀ = 33 µm with the fit's other parameters.</p>
<table><tr><th>Ladder slope ratio (median)</th><th>Data</th><th>Pass model</th><th>Geometry only</th><th>Diffusion only</th><th>Coupling only</th><th>Both</th></tr>
<tr><td>X</td><td>{f(pts["x"]["data"])}</td><td>{f(pts["x"]["pas"])}</td><td>{f(pts["x"]["point"])}</td><td>{f(pts["x"]["nok"])}</td><td>{f(pts["x"]["nod"])}</td><td>{f(pts["x"]["full"])}</td></tr>
<tr><td>Y (RC kept on)</td><td>{f(pts["y"]["data"])}</td><td>{f(pts["y"]["pas"])}</td><td>{f(pts["y"]["point"])}</td><td>{f(pts["y"]["nok"])}</td><td>{f(pts["y"]["nod"])}</td><td>{f(pts["y"]["full"])}</td></tr></table>
<p>In the σ₀-removed arms, coupling and diffusion each add about 0.07 on X. With σ₀ kept, the same term falls to {f(pts["x"]["free"] - pts["x"]["freenok"], ".3f")} of the {f(pts["x"]["free"] - pts["x"]["point"], ".3f")} excess. So the size of "coupling's share" depends on how same-time sharing is parametrised. <b>What is firm is that same-time sharing, by any name, is a substantial part of the X bias.</b> The time shift sits at the track ends and beyond them, as the argument in section 2 expects. In the middle 60 % of the track, data move about half as much as any arm with diffusion, close to the arm with coupling only. At and beyond the ends, the data need diffusion. This is one chamber and the difference inside the track is about 5 ns in 780 ns.</p>''')

    A('''<h2>7. Wording for the paper</h2>
<p><i>"Single-time-per-strip reconstruction reads tracks too steep. The literature attributes this to capacitive coupling and edge strips; those studies have not separated coupling from diffusion and geometry. In our chamber, the bias arises from same-time charge sharing between neighbouring strips combined with depth mixing by drift diffusion, each comparable on the view across the resistive strips' direction [X], with resistive spreading added on the other. The same-time sharing cannot be a pure nearest-neighbour coupling of the size needed to replace the prompt width: its dependence on the position in the strip requires a smooth component and caps a same-time floor at about 7–9 %. On the view across the resistive strips, the smooth component is what the position of the resistive strips predicts: each strip lies over the boundary between two pad columns and shares its charge between them. The physical origin of the floor is not identified."</i></p>
<h2>8. What this does not rule out</h2><ul>
<li>Only chamber A. The strength of coupling depends on the board stack and the electronics, so other chambers may differ.</li>
<li>Near-normal samples for sections 3 and the track held at the pass fit for the joint fits; the pass itself was calibrated with no coupling.</li>
<li>The bottom-up circuit estimate uses an assumed board stack and DREAM impedances; a factor of 3–5 either way is not excluded.</li>
<li>Non-Gaussian footprints with long tails are not excluded by the floor; Lorentzian tails match the −2 strip on X but not Y.</li>
<li>The fall of the −1 ratio with amplitude and the data lying below all models near the strip centre are unexplained.</li>
<li>Noise correlations could not be tested with the saved windows.</li>
<li>Section 4 uses kernels at one sheet resistance (4 MΩ/□) and the production insulator. The fate of charge that lands over a gap is not known, and the two limits differ by up to 0.15 mm in the equivalent width. The ion share is not settled (f<sub>ion</sub> 0.91 against the 0.2 that reproduces the rise), and it moves the width by 0.04 mm.</li>
<li>The registration from the phase is model-dependent, fixes only |u|, and disagrees with the photos unless they lie at the low end of the board. The X kernel is averaged over y; at the deposit row the checkerboard puts only one of the two columns under the strip, and the second one fills in as the charge spreads along the strip.</li></ul>
<h2>Regenerate</h2><pre>coupling/observables.py, profile.py, boundary.py, fit_kernel.py (run_fits.sh) on the window pickles → results/coupling_*;
coupling/imaging_kernel.py KERNELS.npz --out results/coupling_imaging_kernel.json   (on lxplus: the kernels are 1.3 GB each,
    EOS /eos/user/d/dneff/coupling_imaging_2026-12-16/kern/, copies of $WORK_DATA/MX17_Geant/strip780/kern/)
coupling/imaging_phase.py $WORK_DATA/paper2_hits/windows/*.pkl --kernel results/coupling_imaging_kernel.json --out results/coupling_imaging_phase.json
coupling/make_report.py</pre>''')
    open(os.path.join(OUT, 'report.html'), 'w').write('\n'.join(html))
    print(os.path.join(OUT, 'report.html'))


if __name__ == '__main__':
    main()
