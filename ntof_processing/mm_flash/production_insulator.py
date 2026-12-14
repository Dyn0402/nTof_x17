#!/usr/bin/env python3
"""Every number of the flash accounting that involves the insulator, at the shipped value, at the production
central value and at the two ends of the production bracket (2026-12-14).

Reads results_board.json (shipped) and results_board_<case>.json (board_accounting.py --insulator <case>),
adds the quantities of the gamma-flash study (ntof_gamma_flash/) that follow from c', D or the capture, and
writes results_production_insulator.json and production_insulator_table.md.

For every quantity the column `dep` says what it depends on:
    c'       the capacitance of the sheet alone (charge to voltage, energy, the sag, the gain loss);
    D        the diffusivity 1/(rho_s c') alone (drain time, spread in the flash window, return current);
    rho_s    the sheet resistance alone (resistance of one strip), which the data do not fix;
    capture  the pad-plane capture fraction (a named input of the kernels, insulator.CAPTURE);
    none     measured, does not involve the insulator.
The data fix the product rho_s c' = 1/D. The default (`hold D`) keeps D, so rho_s moves as 1/c'.
"""
import json
import math
import pathlib

import insulator as INS

HERE = pathlib.Path(__file__).parent
ORDER = INS.ORDER                      # shipped, prod_c_low, prod_central, prod_c_high
V_E = 22.0                             # V, gain e-fold used by the gamma-flash study
SIGMA_REPORT = 90.0                    # pC/cm2, avalanche charge density in section 7 of the study's report
SIGMA_RECOVERY = 100.0                 # pC/cm2, chamber-average dedicated pulse in gain_recovery/FINDINGS.md
R_DEFICIT_QUOTED = 4.5                 # %, dedicated-minus-parasitic gain deficit at t=0 predicted for the shipped c'
R_MEAS = {'A': (4.6, 0.9), 'C': (2.7, 1.2)}   # %, gain_recovery/results/fixed_tau_fit.csv, tau = 17 ms, free offset
TAU_FIT_MS = {'A': (58.0, 17.0), 'C': (82.0, 48.0)}   # free tau, no offset
K_MEAS_RANGE = (0.55e-3, 1.46e-3)      # per pC, mean-field k over the variants of strip_waveform/FINDINGS.md
K_PLUS_KS = 1.265e-3                   # per pC, k + k_s of the "self" variants (1.25-1.28e-3)
A_BAND_REPO_CM2, A_BAND_BRIEF_CM2 = 3.10, 5.65
Q_DED_A_NC = 142.0                     # nC, dedicated pulse, chamber A (abs_gain/FINDINGS.md)
GAIN_A, N_PRIMARY_A = 2.5e4, 3.5e7
CH_PC = 120.0                          # pC per readout channel, chamber A
LIVE_AREA_CM2 = 398.58 * 361.9 / 100.0


def load(case):
    f = 'results_board.json' if case == 'shipped' else f'results_board_{case}.json'
    return json.load(open(HERE / f))


def main():
    B = {c: load(c) for c in ORDER}
    S = {c: INS.sheet(c, 'D') for c in ORDER}
    S_rho = {c: INS.sheet(c, 'rho') for c in ORDER}
    cp = {c: INS.CASES[c].cprime for c in ORDER}
    ratio = {c: INS.CASES[c].ratio for c in ORDER}
    W = {c: B[c]['working_point'] for c in ORDER}
    rows = []

    def add(group, name, where, dep, vals, fmt='{:.3g}', note=''):
        rows.append(dict(group=group, name=name, where=where, dep=dep, note=note,
                         values={c: v for c, v in zip(ORDER, vals)},
                         text={c: (fmt.format(v) if isinstance(v, (int, float)) else str(v))
                               for c, v in zip(ORDER, vals)}))

    def per(f):
        return [f(c) for c in ORDER]

    # ---------------- the stack ----------------
    add('stack', 'effective insulator thickness d_eff (um)', 'board_accounting SOURCES', 'c\'',
        per(lambda c: INS.CASES[c].d_eff_um), '{:.1f}')
    add('stack', 'c\' (uF/m2)', 'accounting, report, gain_recovery, strip_waveform', 'c\'',
        per(lambda c: cp[c] * 1e6), '{:.4f}')
    add('stack', 'c\' relative to shipped', '', 'c\'', per(lambda c: ratio[c]), '{:.3f}')
    add('stack', 'pad share of c\', (eps/d_eff)/(1/g + eps/d_eff) = S(0)/C(0) of a continuous sheet', 'kernels',
        'capture', per(lambda c: INS.CASES[c].pad_share), '{:.3f}',
        'shipped 0.882 is the sum-rule value quoted for the kernels; the new kernels give 0.90 to 0.92')

    # ---------------- diffusion (D) ----------------
    add('diffusion', 'sheet diffusivity D = 1/(rho_s c\') (m2/s), data fix it', 'board_accounting', 'D',
        per(lambda c: S[c]['D_m2_s']), '{:.3f}')
    add('diffusion', 'drain time tau = L^2/(pi^2 D) (ms)', 'report, gain_recovery, make_report section 7', 'D',
        per(lambda c: S[c]['tau_drain_s'] * 1e3), '{:.1f}')
    add('diffusion', 'spread in the 9 us flash window sqrt(2 D t) (mm)', 'board_accounting', 'D',
        per(lambda c: math.sqrt(2 * S[c]['D_m2_s'] * 9e-6) * 1e3), '{:.2f}')
    add('diffusion', 'image-return current Q/tau at 700/540 V (nA)', 'report, board_stack caption', 'D',
        per(lambda c: W[c]['drain_return']['current_nA']), '{:.1f}')
    add('diffusion', 'sheet resistance rho_s = 1/(D c\'), central (MOhm/sq)', 'report ("frozen 2 MOhm/sq")', 'rho_s',
        per(lambda c: S[c]['rho_s_MOhm']), '{:.2f}')
    add('diffusion', 'rho_s band from the charge spread (MOhm/sq)',
        'RESPONSE_SIM_PLAN T14; production redone with each stack\'s own kernels', 'rho_s',
        per(lambda c: f"{S[c]['rho_s_band_MOhm'][0]:.2f}-{S[c]['rho_s_band_MOhm'][1]:.2f}"))
    add('diffusion', 'resistance of one strip rho_s L/w, w = 550 um (GOhm)', '', 'rho_s',
        per(lambda c: S[c]['rho_s_MOhm'] * 1e6 * INS.ESL_LEN_M / 550e-6 / 1e9), '{:.2f}')
    add('diffusion', 'ALTERNATIVE, rho_s held at 2 MOhm/sq: D (m2/s)', 'not supported by the data', 'rho_s',
        per(lambda c: S_rho[c]['D_m2_s']), '{:.3f}')
    add('diffusion', 'ALTERNATIVE, rho_s held at 2 MOhm/sq: drain time (ms)', 'not supported by the data', 'rho_s',
        per(lambda c: S_rho[c]['tau_drain_s'] * 1e3), '{:.1f}')
    for arm in ('A', 'C'):
        t, e = TAU_FIT_MS[arm]
        d = INS.ESL_LEN_M ** 2 / (math.pi ** 2 * t * 1e-3)
        add('diffusion', f'rho_s needed for the fitted recovery tau = {t:.0f} +- {e:.0f} ms, chamber {arm} (MOhm/sq)',
            'gain_recovery', 'rho_s (with D from the fit)',
            per(lambda c: 1.0 / (d * cp[c]) / 1e6), '{:.1f}',
            'compare with the band above; D = %.2f m2/s is below the band for every insulator' % d)

    # ---------------- charge to voltage (c') ----------------
    add('c\'', 'charge density per e-fold, sig0 = c\' V_e (pC/cm2), V_e = 21.7 V', 'board_accounting', 'c\'',
        per(lambda c: B[c]['board']['sig0_pC_cm2']), '{:.0f}')
    add('c\'', 'sag from the chamber-average parasitic density, 66 pC/cm2 (V)', 'report, cartoon', 'c\'',
        per(lambda c: W[c]['sag_V']['chamber_avg']), '{:.2f}')
    add('c\'', 'sag at strip 32 from the waveform lobe, dedicated (V)', 'board_accounting', 'c\'',
        per(lambda c: W[c]['sag_V']['local_ded']), '{:.1f}')
    add('c\'', 'sag at strip 32 from the compression, parasitic (V) = V_e ln(1+x)', 'report step 3', 'none',
        per(lambda c: W[c]['sag_V']['local_par']), '{:.2f}',
        'measured: the deficit gives the sag directly, c\' cancels')
    add('c\'', 'density at strip 32 from the compression, parasitic (pC/cm2)', 'report step 3', 'c\'',
        per(lambda c: W[c]['sigma_par']['from_compression']), '{:.0f}')
    add('c\'', 'enhancement over the chamber average, from the compression', 'report ("~3x")', 'c\'',
        per(lambda c: W[c]['enhancement']['compression']), '{:.2f}')
    add('c\'', 'enhancement over the chamber average, from the waveform lobe', 'report ("~4x")', 'capture',
        per(lambda c: W[c]['enhancement']['lobe']), '{:.2f}')
    add('c\'', 'compression / lobe (the two densitometers)', 'report ("same answer to ~40 %")', 'c\'',
        per(lambda c: W[c]['enhancement']['compression'] / W[c]['enhancement']['lobe']), '{:.2f}')
    add('c\'', 'per-proton deficit predicted from the lobe density (%)  [measured 7.6]', 'report, board_compression',
        'c\'', per(lambda c: 100 * W[c]['deficit']['predicted_from_lobe']), '{:.1f}')
    add('c\'', 'per-proton deficit predicted from the chamber average (%)  [measured 7.6]', 'report', 'c\'',
        per(lambda c: 100 * W[c]['deficit']['predicted_if_uniform']), '{:.1f}')
    add('c\'', 'stored energy of the sheet, parasitic average 66 pC/cm2, whole chamber (uJ)', 'new', 'c\'',
        per(lambda c: 0.5 * (W[c]['sigma_par']['chamber_avg'] * 1e-8) ** 2 / cp[c] * LIVE_AREA_CM2 * 1e-4 * 1e6),
        '{:.3f}')
    add('c\'', 'deficit measured at strip 32 (%)', 'report', 'none',
        per(lambda c: 100 * W[c]['deficit']['measured']), '{:.1f}')

    # ---------------- gamma-flash study, c' ----------------
    add('gamma-flash', 'sag at the end of a 90 pC/cm2 pulse (V)', 'report section 7 ("about 2 V")', 'c\'',
        per(lambda c: SIGMA_REPORT * 1e-8 / cp[c]), '{:.2f}')
    add('gamma-flash', 'gain lower for the last electrons, 1-exp(-dV/22 V) (%)', 'report section 7 ("about 8 %")',
        'c\'', per(lambda c: 100 * (1 - math.exp(-SIGMA_REPORT * 1e-8 / cp[c] / V_E))), '{:.1f}')
    pred = {c: R_DEFICIT_QUOTED / ratio[c] for c in ORDER}
    add('gamma-flash', 'dedicated-minus-parasitic gain deficit at t = 0, predicted (%)',
        'gain_recovery, report figure 11', 'c\' (D for the time)', [pred[c] for c in ORDER], '{:.1f}',
        'quoted 4.5 % for the shipped c\', scaled by c\'(shipped)/c\'; the time dependence follows D')
    add('gamma-flash', 'the same, both pulse types: gain lower after a dedicated pulse, average (%)',
        'gain_recovery/FINDINGS.md ("about 9 %")', 'c\'', [2 * pred[c] for c in ORDER], '{:.1f}')
    for arm, (m, e) in R_MEAS.items():
        add('gamma-flash', f'measured minus prediction at t = 0, chamber {arm} ({m} +- {e} %), in sigma',
            'gain_recovery', 'c\'', [(m - pred[c]) / e for c in ORDER], '{:+.1f}')
    wm = (R_MEAS['A'][0] / R_MEAS['A'][1] ** 2 + R_MEAS['C'][0] / R_MEAS['C'][1] ** 2) / \
         (1 / R_MEAS['A'][1] ** 2 + 1 / R_MEAS['C'][1] ** 2)
    we = (1 / R_MEAS['A'][1] ** 2 + 1 / R_MEAS['C'][1] ** 2) ** -0.5
    add('gamma-flash', f'A and C combined ({wm:.2f} +- {we:.2f} %), in sigma', 'gain_recovery', 'c\'',
        [(wm - pred[c]) / we for c in ORDER], '{:+.1f}')
    add('gamma-flash', 'gain deficit at 1 ms after a dedicated pulse, chamber A (%)', 'report, FINDINGS',
        'none', [2 * R_MEAS['A'][0]] * 4, '{:.1f}', 'extrapolated from the measured amplitude (2 x 4.6 %), not from c\'')
    # k = 1/(0.425 A_band c' V_e): c' in F/cm2 = c'[F/m2]*1e-4, A in cm2 -> F; times V -> C; per pC -> *1e-12
    kp = {c: 1.0 / (0.425 * A_BAND_REPO_CM2 * cp[c] * 1e-4 * V_E / 1e-12) for c in ORDER}
    add('gamma-flash', 'in-pulse sag coefficient k predicted, band 3.10 cm2 (1e-4 per pC)',
        'strip_waveform/FINDINGS.md 2.4', 'c\'', [kp[c] * 1e4 for c in ORDER], '{:.2f}')
    add('gamma-flash', 'same with the brief\'s band 5.65 cm2 (1e-4 per pC)', 'strip_waveform/FINDINGS.md 2.4', 'c\'',
        [kp[c] * A_BAND_REPO_CM2 / A_BAND_BRIEF_CM2 * 1e4 for c in ORDER], '{:.2f}')
    add('gamma-flash', 'fitted k (0.55-1.46e-3) over the prediction, band 3.10 cm2',
        'strip_waveform/FINDINGS.md', 'c\'',
        [f'{K_MEAS_RANGE[0] / kp[c]:.1f}-{K_MEAS_RANGE[1] / kp[c]:.1f}' for c in ORDER])
    add('gamma-flash', 'fitted k + k_s (1.27e-3) over the prediction, band 3.10 cm2',
        'strip_waveform/FINDINGS.md', 'c\'', [K_PLUS_KS / kp[c] for c in ORDER], '{:.2f}')
    add('gamma-flash', 'sheet c\' that the fitted k would need, band 3.10 cm2 (uF/m2)', 'new', 'c\'',
        [f'{1e6 * kp[c] * cp[c] / K_MEAS_RANGE[1]:.2f}-{1e6 * kp[c] * cp[c] / K_MEAS_RANGE[0]:.2f}' for c in ORDER])

    # ---------------- capture ----------------
    cs = INS.CAPTURE_SENSITIVITY
    add('capture', 'capture fraction used (named input)', 'everywhere', 'capture', [INS.CAPTURE] * 4, '{:.3f}',
        'the table is computed with the present value in every column')
    add('capture', 'capture with the solver ratios of each stack (static solve, 2026-12-14)',
        'MX17_Geant PRODUCTION_INSULATOR_2026-12-14.md', 'capture',
        per(lambda c: cs[c]), '{:.3f}', 'solver 0.8530 shipped, 0.8501 / 0.8600 / 0.8750 production')
    add('capture', 'gain of chamber A at 540 V (10^4), measured through the capture', 'abs_gain/FINDINGS.md',
        'capture', per(lambda c: GAIN_A * INS.CAPTURE / cs[c] / 1e4), '{:.2f}',
        'present value 2.5e4; independent of c\' and D')
    add('capture', 'primary electrons per dedicated pulse in A (10^7)', 'abs_gain/FINDINGS.md', 'capture',
        per(lambda c: N_PRIMARY_A * cs[c] / INS.CAPTURE / 1e7), '{:.2f}', 'N = Q/(G e) and G ~ 1/capture')
    add('capture', 'charge per readout channel in A (pC)', 'report section 8', 'capture',
        per(lambda c: CH_PC * cs[c] / INS.CAPTURE), '{:.0f}')
    add('capture', 'uniform strip share at 700/540 V (pC)', 'board_accounting', 'capture',
        per(lambda c: W[c]['expected_uniform_pC'] * cs[c] / INS.CAPTURE), '{:.0f}')
    add('capture', 'strip 32 over the uniform share', 'board_accounting ("4.1")', 'capture',
        per(lambda c: W[c]['residual'] * INS.CAPTURE / cs[c]), '{:.2f}')

    # ---------------- no dependence ----------------
    add('none', 'charge of the chamber per pulse from the HV current (nC)', 'report', 'none',
        [W[c]['q_imon_nC'] for c in ORDER], '{:.1f}')
    add('none', 'chamber-average parasitic density (pC/cm2)', 'report', 'none',
        [W[c]['sigma_par']['chamber_avg'] for c in ORDER], '{:.1f}')
    add('none', 'gain e-fold (V)', 'report', 'none', [B[c]['board']['e_fold_V']['mid'] for c in ORDER], '{:.1f}')

    out = dict(cases=ORDER,
               insulator={c: dict(d_eff_um=INS.CASES[c].d_eff_um, cprime_uF_m2=cp[c] * 1e6, ratio=ratio[c],
                                  pad_share=INS.CASES[c].pad_share) for c in ORDER},
               mx17_geant_check=INS.check_against_mx17_geant(), rows=rows,
               combined_recovery=dict(mean_pct=wm, err_pct=we),
               inputs=dict(V_E=V_E, SIGMA_REPORT=SIGMA_REPORT, SIGMA_RECOVERY=SIGMA_RECOVERY,
                           R_DEFICIT_QUOTED=R_DEFICIT_QUOTED, R_MEAS=R_MEAS, TAU_FIT_MS=TAU_FIT_MS,
                           K_MEAS_RANGE=K_MEAS_RANGE, A_BAND_REPO_CM2=A_BAND_REPO_CM2,
                           A_BAND_BRIEF_CM2=A_BAND_BRIEF_CM2, CAPTURE=INS.CAPTURE))
    json.dump(out, open(HERE / 'results_production_insulator.json', 'w'), indent=1, default=float)

    L = ['| group | quantity | depends on | ' + ' | '.join(
        ['shipped', 'prod. smallest c\'', 'prod. central', 'prod. largest c\''])
         + ' |', '|---|---|---|---|---|---|---|']
    for r in rows:
        L.append(f"| {r['group']} | {r['name']} | {r['dep']} | " + ' | '.join(r['text'][c] for c in ORDER) + ' |')
    (HERE / 'production_insulator_table.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
