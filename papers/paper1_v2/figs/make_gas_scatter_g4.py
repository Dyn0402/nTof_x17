#!/usr/bin/env python3
"""make_gas_scatter_g4.py -- Paper I: multiple scattering in 30 mm of the drift gas, from a Geant4 simulation.

    .venv/bin/python papers/paper1_v2/figs/make_gas_scatter_g4.py [--rerun] [--n 100000]
        [--out papers/paper1_v2/figs/out/gas_scatter_g4]

Replaces the Highland/Gaussian toy of make_gas_scatter.py as the producer of the paper figure (Dylan 2026-12-17:
"just run a geant4 simulation for this", true scale, the full 30 mm design gap, no panel (c)). The toy is still run,
at L = 30 mm, for the comparison lines of panel (b).

Simulation (gas_scatter_g4/, Geant4 11.4.3): a 30.0 mm slab of Ar/iC4H10 95/5 by volume at 1 atm, 20 C (1.703 mg/cm3,
X0 = 119.7 m as in mcs_common) in vacuum; the primary enters at normal incidence; G4EmStandardPhysics_option4
(Goudsmit-Saunderson MSC with the Mott correction for e+-, WentzelVI + single Coulomb scattering for muons); max step
0.1 mm in the gas. Only the primary is followed; its step points and exit direction are written per event.
e- at 3, 4, 5, 6, 8, 10, 12, 16 MeV and mu- at 4 GeV, --n events each. Two checks at 3 MeV with max steps of 1 mm
and 30 mm (the exit angle must not depend on the step limit).

The binary output goes to /tmp/gas_scatter_g4_build (with the build); the per-event summary is cached as
$WORK_DATA/claude-jobs/gas_scatter_g4/g4_<tag>.npz (~7 MB each) and reused unless --rerun.

Quantities, per event that leaves through the downstream face, in both projections (x and y pooled):
  exit - entry : projected angle of the exit direction (the entry direction is the z axis);
  fit - entry  : projected angle of the straight line fitted with uniform weights to the path sampled every 0.1 mm
                 in z (as a TPC samples it), against the entry direction;
  deviation    : rms over z of the path's distance from that line.
The angle distributions have a Gaussian core and single-scatter tails. The width quoted is the Gaussian core width
(sigma of the Gaussian whose truncation to the central 98 % has the same variance as the data), which is how the
Highland theta0 is defined; the plain rms, inflated by the tails, is written too. "tail" = fraction of projected
angles beyond 5 core widths (a Gaussian puts 6e-7 there).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', '..')]
import paper_style as ps  # noqa: E402
import mcs_common as mc  # noqa: E402
import make_gas_scatter as toy  # noqa: E402

L = 30.0                     # mm, design drift gap (Dylan: general, not chamber A's 28.2 mm)
DZ = 0.1
MEAS_ANG = 0.73              # deg, chamber resolution on muons (mean of X 0.76 / Y 0.69, chamber A Runs 1+2)
PITCH = 0.78
SIG_POS = 0.12
T_E = (3, 4, 5, 6, 8, 10, 12, 16)
T_MU = 4000.0
G4_SRC = os.path.join(HERE, 'gas_scatter_g4')
G4_SH = '/home/dylan/Software/geant4-11.4.3/bin/geant4.sh'
BUILD = os.environ.get('G4_BUILD_DIR', '/tmp/gas_scatter_g4_build')
CACHE = os.path.join(os.environ.get('WORK_DATA', os.path.expanduser('~/work_data')), 'claude-jobs', 'gas_scatter_g4')
N_PATHS = 12                 # full paths kept per configuration (for panel a)


def configs(n):
    c = [(f'e{T}', 'e-', float(T), n, 0.1) for T in T_E]
    c.append(('mu4000', 'mu-', T_MU, n, 0.1))
    c += [('e3_step1', 'e-', 3.0, n // 5, 1.0), ('e3_step30', 'e-', 3.0, n // 5, 30.0)]
    return c


def build():
    exe = os.path.join(BUILD, 'gas_scatter_g4')
    if os.path.exists(exe):
        return exe
    os.makedirs(BUILD, exist_ok=True)
    subprocess.run(['bash', '-c', f'source {G4_SH} && cd {BUILD} && cmake -DCMAKE_BUILD_TYPE=Release {G4_SRC} '
                    f'> cmake.log && make -j4 > make.log'], check=True)
    return exe


def read_bin(fn):
    b = open(fn, 'rb').read()
    off, out = 0, []
    while off < len(b):
        n, st = np.frombuffer(b, np.int32, 2, off)
        h = np.frombuffer(b, np.float32, 6, off + 8)
        p = np.frombuffer(b, np.float32, 3 * n, off + 32).reshape(n, 3).astype(float)
        off += 32 + 12 * n
        out.append((int(st), h.astype(float), p))
    return out


def sample_path(p, zg):
    """Path (x, y) at the depths zg: interpolation in z when z increases along the path, else (rare) uniform in path
    length, mapped onto the same number of samples."""
    z = p[:, 2]
    dz = np.diff(z)
    if np.all(dz >= 0):
        k = np.concatenate([[True], dz > 0])        # drop repeated depths (steps shorter than float32 resolution)
        return np.interp(zg, z[k], p[k, 0]), np.interp(zg, z[k], p[k, 1]), zg, True
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    sg = np.linspace(0, s[-1], len(zg))
    return np.interp(sg, s, p[:, 0]), np.interp(sg, s, p[:, 1]), np.interp(sg, s, z), False


def line_fit(z, u):
    zc = z - z.mean()
    sl = (u - u.mean()) @ zc / (zc @ zc)
    res = u - u.mean() - sl * zc
    return sl, res


def summarise(fn, tag):
    ev = read_bin(fn)
    zg = np.linspace(0, L, int(round(L / DZ)) + 1)
    n = len(ev)
    d = {k: np.full(n, np.nan) for k in ('t_out', 'max_defl', 'thx', 'thy', 'fx', 'fy', 'devx', 'devy', 'maxresx',
                                          'maxresy')}
    d['status'] = np.zeros(n, int)
    d['mono'] = np.zeros(n, bool)
    px, py = [], []
    for i, (st, h, p) in enumerate(ev):
        d['status'][i] = st
        d['t_out'][i], d['max_defl'][i] = h[1], h[2]
        if st != 1:
            continue
        d['thx'][i], d['thy'][i] = np.arctan2(h[3], h[5]), np.arctan2(h[4], h[5])
        x, y, z, mono = sample_path(p, zg)
        d['mono'][i] = mono
        sx, rx = line_fit(z, x)
        sy, ry = line_fit(z, y)
        d['fx'][i], d['fy'][i] = np.arctan(sx), np.arctan(sy)
        d['devx'][i], d['devy'][i] = np.sqrt(np.mean(rx ** 2)), np.sqrt(np.mean(ry ** 2))
        d['maxresx'][i], d['maxresy'][i] = np.max(np.abs(rx)), np.max(np.abs(ry))
        if len(px) < N_PATHS and mono:
            px.append(x)
            py.append(y)
    d['paths_x'], d['paths_y'], d['zg'] = np.array(px), np.array(py), zg
    d['t_in'] = ev[0][1][0]
    out = os.path.join(CACHE, f'g4_{tag}.npz')
    np.savez_compressed(out, **d)
    return out


def run_all(n):
    exe = build()
    os.makedirs(CACHE, exist_ok=True)
    procs = []
    for k, (tag, part, T, nev, step) in enumerate(configs(n)):
        fn = os.path.join(BUILD, f'{tag}.bin')
        log = open(os.path.join(BUILD, f'{tag}.log'), 'w')
        cmd = f'source {G4_SH} && {exe} {part} {T} {nev} {fn} {1000 + k} {L} {step}'
        procs.append((tag, fn, subprocess.Popen(['bash', '-c', cmd], stdout=log, stderr=subprocess.STDOUT)))
    for tag, fn, p in procs:
        if p.wait() != 0:
            raise RuntimeError(f'Geant4 run {tag} failed, see {BUILD}/{tag}.log')
        summarise(fn, tag)
        os.remove(fn)
        print('done', tag)
    shutil.copy(os.path.join(BUILD, 'e3.log'), os.path.join(CACHE, 'e3.log'))


def core_sigma(th):
    """Gaussian core width: sigma of the Gaussian whose truncation at the central 98 % of |th| has the observed
    variance."""
    th = th[np.isfinite(th)]
    c = np.quantile(np.abs(th), 0.98)
    v = np.mean(th[np.abs(th) < c] ** 2)

    def f(s):
        a = c / s
        return s * s * (1 - 2 * a * norm.pdf(a) / (2 * norm.cdf(a) - 1)) - v
    return brentq(f, 0.3 * np.sqrt(v), 3 * np.sqrt(v))


def stats(tag, nboot=40, seed=7):
    d = np.load(os.path.join(CACHE, f'g4_{tag}.npz'))
    ok = d['status'] == 1
    th = np.stack([d['thx'][ok], d['thy'][ok]], 1)
    fi = np.stack([d['fx'][ok], d['fy'][ok]], 1)
    dv = np.stack([d['devx'][ok], d['devy'][ok]], 1)
    mr = np.stack([d['maxresx'][ok], d['maxresy'][ok]], 1)

    def est(idx):
        t, f = th[idx].ravel(), fi[idx].ravel()
        se, sf = core_sigma(t), core_sigma(f)
        return np.array([se, sf, sf / se, np.sqrt(np.mean(t ** 2)), np.sqrt(np.mean(f ** 2)),
                         np.mean(np.abs(t) > 5 * se), np.mean(np.abs(f) > 5 * sf),
                         np.sqrt(np.mean(dv[idx] ** 2))])
    n = len(th)
    v0 = est(np.arange(n))
    rng = np.random.default_rng(seed)
    bs = np.array([est(rng.integers(0, n, n)) for _ in range(nboot)])
    er = bs.std(0)
    names = ['exit_minus_entry_core_deg', 'fit_minus_entry_core_deg', 'fit_over_exit', 'exit_minus_entry_rms_deg',
             'fit_minus_entry_rms_deg', 'tail_frac_exit_gt5core', 'tail_frac_fit_gt5core', 'deviation_rms_mm']
    deg = {0, 1, 3, 4}
    r = {}
    for i, k in enumerate(names):
        s = np.degrees if i in deg else (lambda x: x)
        r[k] = float(s(v0[i]))
        r[k + '_err'] = float(s(er[i]))
    t_in = float(d['t_in'])
    m = mc.MMU if tag.startswith('mu') else mc.ME
    r.update(T_MeV=t_in, n_events=int(len(ok)), frac_exit_downstream=float(ok.mean()),
             frac_backscattered=float(np.mean(d['status'] == 2)), frac_stopped=float(np.mean(d['status'] == 0)),
             frac_nonmonotonic_z=float(1 - d['mono'][ok].mean()),
             energy_loss_mean_keV=float(1e3 * np.mean(t_in - d['t_out'][ok])),
             energy_loss_median_keV=float(1e3 * np.median(t_in - d['t_out'][ok])),
             deviation_median_mm=float(np.median(dv)),
             frac_maxres_gt_pitch=float(np.mean(mr.max(1) > PITCH)),
             frac_maxres_gt_posres=float(np.mean(mr.max(1) > SIG_POS)),
             frac_single_step_defl_gt5core=float(np.mean(d['max_defl'][ok] > 5 * np.radians(r[names[0]]))),
             highland_deg=float(np.degrees(mc.highland(mc.x_over_X0('gas', L), t_in, m))),
             lynch_dahl_deg=float(np.degrees(mc.lynch_dahl('gas', L, t_in, m)[0])))
    r['core_over_highland'] = r['exit_minus_entry_core_deg'] / r['highland_deg']
    r['core_over_lynch_dahl'] = r['exit_minus_entry_core_deg'] / r['lynch_dahl_deg']
    return r, d


def crossing(Ts, ys, level):
    """Energy where ys(T) falls through level, interpolating ys linearly in 1/T (ys ~ 1/p)."""
    Ts, ys = np.asarray(Ts, float), np.asarray(ys, float)
    for i in range(len(Ts) - 1):
        if (ys[i] - level) * (ys[i + 1] - level) <= 0:
            a, b = 1 / Ts[i], 1 / Ts[i + 1]
            u = a + (level - ys[i]) * (b - a) / (ys[i + 1] - ys[i])
            return 1 / u
    return float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'out', 'gas_scatter_g4'))
    ap.add_argument('--n', type=int, default=100000)
    ap.add_argument('--rerun', action='store_true')
    a = ap.parse_args()
    if a.rerun or not all(os.path.exists(os.path.join(CACHE, f'g4_{c[0]}.npz')) for c in configs(a.n)):
        run_all(a.n)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ps.use()

    S, D = {}, {}
    for c in configs(a.n):
        S[c[0]], D[c[0]] = stats(c[0])
    # Highland toy at the same 30 mm (make_gas_scatter.py functions, its module gap set to L)
    toy.L = L
    rng = np.random.default_rng(20261217)
    toy_T = np.arange(3.0, 16.01, 0.25)
    toy_S = [toy.stats(float(T), 20000, rng) for T in toy_T]
    toy_tab = {f'{T}MeV': toy.stats(float(T), 80000, rng) for T in T_E}
    toy_tab['mu4000'] = toy.stats(T_MU, 20000, rng, m=mc.MMU)

    Te = np.array(T_E, float)
    ge = np.array([S[f'e{T}']['exit_minus_entry_core_deg'] for T in T_E])
    gf = np.array([S[f'e{T}']['fit_minus_entry_core_deg'] for T in T_E])
    gee = np.array([S[f'e{T}']['exit_minus_entry_core_deg_err'] for T in T_E])
    gfe = np.array([S[f'e{T}']['fit_minus_entry_core_deg_err'] for T in T_E])
    t_cross = crossing(Te, gf, MEAS_ANG)
    t_cross_exit = crossing(Te, ge, MEAS_ANG)
    t_cross_toy = crossing(toy_T, [s['fit_minus_entry_rms_deg'] for s in toy_S], MEAS_ANG)
    toy_ratio = float(np.mean([s['fit_over_theta0'] for s in toy_S]))

    # ---------------------------------------------------------------- figure
    W, H = ps.FULL[0], 1.85
    fig = plt.figure(figsize=(W, H))
    rows = [('mu4000', '#555555', r'$\mu$, 4 GeV', 0.0), ('e16', '#56B4E9', '16 MeV', -1.9),
            ('e8', ps.DET_COLOR['det3'], '8 MeV', -4.0), ("e3", ps.ACCENT, '3 MeV', -6.7)]
    ylo, yhi = -8.4, 1.4
    # panel (a) at true scale: its height in inches follows from its width
    ax_l, ax_w, ax_b = 0.035, 0.555, 0.22
    ax_h = ax_w * W * (yhi - ylo) / L / H
    axa = fig.add_axes([ax_l, ax_b, ax_w, ax_h])
    for key, col, lab, off in rows:
        d = D[key]
        zg = d['zg']
        npl = 5
        for k in range(npl):
            axa.plot(zg, off + d['paths_x'][k], color=col, lw=0.8, alpha=0.9, zorder=3)
        axa.plot([0, L], [off, off], color=ps.MUTED, lw=0.5, ls=':', zorder=2)
        axa.text(0.3, off + 0.45, lab, ha='left', va='bottom', fontsize=7, color=col)
        if key == 'e3':
            j = int(np.argmax(np.abs(d['paths_x'][:npl, -1])))
            sl, res = line_fit(zg, d['paths_x'][j])
            ln = d['paths_x'][j] - res
            axa.plot(zg, off + ln, color=ps.MODEL, lw=0.9, ls='--', zorder=4)
            yl = off + ln[-1]
            axa.text(L - 0.3, yl + (0.35 if yl > off else -0.35), 'fitted line', fontsize=7, color=ps.MODEL,
                     ha='right', va='bottom' if yl > off else 'top')
    axa.set_xlim(0, L)
    axa.set_ylim(ylo, yhi)
    axa.set_aspect('equal', adjustable='box')
    axa.set_yticks([])
    axa.spines['left'].set_visible(False)
    axa.grid(False)
    axa.set_xticks([0, 5, 10, 15, 20, 25, 30])
    axa.set_xlabel('depth in the drift gas (mm)')
    # 1 mm scale bar (both axes have the same scale)
    xb = L - 0.8
    axa.plot([xb, xb], [0.2, 1.2], color=ps.INK, lw=1.2, zorder=6)
    axa.text(xb - 0.4, 0.7, '1 mm', fontsize=7, ha='right', va='center', color=ps.INK)

    # panel (b)
    axb = fig.add_axes([0.715, ax_b, 0.275, 0.70])
    hT = toy_T
    # Gaussian model: exit - entry is the Highland theta0; fit - entry is the toy's ratio (0.61) times theta0
    hl = np.degrees(mc.highland(mc.x_over_X0('gas', L), hT))
    axb.plot(hT, hl, color=ps.MODEL, lw=0.7, zorder=2)
    axb.plot(hT, toy_ratio * hl, color=ps.ACCENT, lw=0.7, zorder=2)
    axb.errorbar(Te, ge, gee, color=ps.MODEL, marker='o', ms=3.5, ls='none', elinewidth=1.0, zorder=4, label='exit − entry')
    axb.errorbar(Te, gf, gfe, color=ps.ACCENT, marker='s', ms=3.5, ls='none', elinewidth=1.0, zorder=4, label='fit − entry')
    axb.plot([], [], color=ps.MODEL, lw=0.7, label='Gaussian model')
    axb.axhline(MEAS_ANG, color=ps.DET_COLOR['det3'], lw=0.9, ls='--', zorder=1)
    axb.text(16.8, MEAS_ANG + 0.06, 'chamber\n(muons)', fontsize=7, color=ps.DET_COLOR['det3'], ha='right',
             va='bottom', linespacing=0.95)
    axb.set_xlim(2, 17)
    axb.set_ylim(0, 2.6)
    axb.set_xticks([4, 8, 12, 16])
    axb.set_xlabel('kinetic energy (MeV)')
    axb.set_ylabel('angle spread (°)')
    axb.set_yticks([0, 0.5, 1, 1.5, 2, 2.5])
    axb.legend(loc='upper right', fontsize=7, handlelength=1.5, borderaxespad=0.1, labelspacing=0.25)

    fig.canvas.draw()
    pa, pb = axa.get_position(), axb.get_position()
    fig.text(pa.x0 - 0.03, pb.y1 + 0.02, '(a)', fontsize=ps.BASE_PT, fontweight='bold', va='bottom', ha='left')
    fig.text(pb.x0 - 0.07, pb.y1 + 0.02, '(b)', fontsize=ps.BASE_PT, fontweight='bold', va='bottom', ha='left')
    # check that panel (a) is at true scale
    bb = axa.get_window_extent()
    scale_ratio = ((axa.get_xlim()[1] - axa.get_xlim()[0]) / bb.width) / ((axa.get_ylim()[1] - axa.get_ylim()[0])
                                                                          / bb.height)
    ps.save(fig, a.out)

    # ---------------------------------------------------------------- numbers
    g = mc.MAT['gas']
    rnd = lambda v: round(v, 6) if isinstance(v, float) else v  # noqa: E731
    num = dict(
        simulation=dict(code='Geant4 11.4.3', physics='G4EmStandardPhysics_option4 (Goudsmit-Saunderson MSC with Mott '
                        'correction below 100 MeV for e+-; WentzelVI + single Coulomb scattering for muons)',
                        max_step_mm=0.1, geometry='30.0 mm slab of gas in vacuum, normal incidence',
                        events_per_energy=a.n, secondaries='killed (only the primary is followed)',
                        source='papers/paper1_v2/figs/gas_scatter_g4/'),
        gas=dict(mixture='Ar/iC4H10 95/5 by volume, 1 atm, 20 C', rho_g_cm3=round(g['rho'], 6),
                 X0_m_mcs_common=round(mc.X0_cm('gas') / 100, 2), X0_m_geant4=119.73),
        gap_mm=L, gap_x_over_X0=round(mc.x_over_X0('gas', L), 7),
        width_definition='core = sigma of the Gaussian matching the central 98 % (Highland definition); rms = plain '
                         'rms (tails included); x and y projections pooled; errors from 40 bootstrap resamples',
        geant4={k: {kk: rnd(vv) for kk, vv in v.items()} for k, v in S.items()},
        toy_highland_30mm={k: {kk: rnd(vv) if not isinstance(vv, (np.floating,)) else round(float(vv), 6)
                               for kk, vv in v.items()} for k, v in toy_tab.items()},
        T_fit_core_equals_chamber_MeV=round(t_cross, 2),
        T_exit_core_equals_chamber_MeV=round(t_cross_exit, 2),
        T_fit_equals_chamber_toy_MeV=round(t_cross_toy, 2),
        toy_fit_over_theta0_mean=round(toy_ratio, 4),
        chamber_resolution_muons_deg=MEAS_ANG,
        panel_a_scale_ratio=round(scale_ratio, 4),
        panel_a='first 5 exiting events per configuration, x projection; dashed: line fitted to the most deflected '
                '3 MeV path',
    )
    with open(a.out + '.json', 'w') as f:
        json.dump(num, f, indent=1, default=float)
    hdr = f"{'tag':>10} {'G4 exit':>8} {'G4 fit':>7} {'ratio':>6} {'rms ex':>7} {'dev mm':>7} {'tail':>7} " \
          f"{'Hl':>6} {'toy fit':>7} {'G4/Hl':>6} {'G4/LD':>6}"
    print(hdr)
    for k, s in S.items():
        tk = f"{s['T_MeV']:.0f}MeV" if not k.startswith('mu') else 'mu4000'
        t = toy_tab.get(tk, {})
        print(f"{k:>10} {s['exit_minus_entry_core_deg']:8.4f} {s['fit_minus_entry_core_deg']:7.4f} "
              f"{s['fit_over_exit']:6.3f} {s['exit_minus_entry_rms_deg']:7.3f} {s['deviation_rms_mm']:7.4f} "
              f"{s['tail_frac_exit_gt5core']:7.4f} {s['highland_deg']:6.3f} "
              f"{t.get('fit_minus_entry_rms_deg', float('nan')):7.4f} {s['core_over_highland']:6.3f} "
              f"{s['core_over_lynch_dahl']:6.3f}")
    print('T where fit-entry core = 0.73 deg:', round(t_cross, 2), ' exit:', round(t_cross_exit, 2), ' toy:',
          round(t_cross_toy, 2), ' panel (a) scale ratio', round(scale_ratio, 4))


if __name__ == '__main__':
    main()
