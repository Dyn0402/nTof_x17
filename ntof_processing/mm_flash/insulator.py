"""The insulator under the resistive strips, as one parameter of the flash accounting.

The sheet capacitance c' of the resistive layer (to the mesh and to the pads) is

    c' = eps0 * (1/g + eps_ref / d_eff),     g = 150 um amplification gap,

where d_eff is the thickness of a single layer of permittivity eps_ref = 3.5 that has the same series
capacitance as the real insulator. This is the formula of `MX17_Geant/response/common/constants.py`
(`c_prime`, `prod_c_prime`, `prod_insulator_d_eff_um`). The numbers are defined ONCE here, with their
source, and `check_against_mx17_geant()` compares them with that file when it is present.

Cases (the name goes into the file names of the results):

    shipped       50 um Kapton + 18.76 um acrylic glue over the pads (25 um supplied). The model of the
                  flash study of 2026-08 and 2026-12-03. d_eff = 70.5 um, c' = 0.4985 uF/m2.
    prod_central  Production board 3498-A (B. Mehl, 2026-12-14): 25 um Upilex polyimide (eps_r 3.5) +
                  28 um EM-528 prepreg (eps_r 3.5), prepreg thickness kept over the pad face.
                  d_eff = 53.0 um, c' = 0.644 uF/m2 (x1.29).
    prod_c_low    The corner of the production bracket with the smallest c' (polyimide 3.2, prepreg 3.2,
                  28 um over the pads). d_eff = 58.0 um, c' x1.19.
    prod_c_high   The corner with the largest c' (polyimide 3.5, prepreg 3.8, resin of the channels taken
                  from the 28 um, so 20.8 um over the pads). d_eff = 44.2 um, c' x1.53.

What the data fix and what they do not. The charge spread measured on the waveforms (T2b of the response
simulation) fixes the sheet diffusivity D = 1/(rho_s c'), the product, not each factor. `HOLD_D` (default)
keeps D at its shipped value, so rho_s changes as 1/c'. `HOLD_RHO` keeps rho_s = 2 MOhm/sq and lets D change.
rho_s itself was never measured on our boards (it is a frozen choice inside the T2b band), so HOLD_D is the
statement the data support.

CAPTURE is a NAMED INPUT. It is the fraction of the charge on the resistive layer that is imaged on the pad
plane (the mesh takes the rest). It comes from the weighting-potential solver of the SHIPPED insulator. The
solver was run on the production insulator on 2026-12-14
(MX17_Geant design/report/PRODUCTION_INSULATOR_2026-12-14.md). The prompt sum rule S(0)/C(0) goes from 0.882 to
between 0.90 and 0.92, but the capture goes from 0.853 to 0.860 only (0.850 to 0.875 over the bracket). The
first copper layer under the pads is 100 um below them in the production board, not 264 um, and it takes back
most of the gain. CAPTURE_SENSITIVITY below holds these solver ratios. The same report redid the T2b
sheet-resistance band with each stack's own kernels (RHO_S_BAND_REDO_MOHM).
"""
import os
import sys

EPS0 = 8.8541878128e-12          # F/m
GAP_M = 150e-6                   # amplification gap
EPS_REF = 3.5                    # reference permittivity of d_eff (Kapton)

# ---- shipped insulator (MX17_Geant constants.py: KAPTON_*, GLUE_*) --------------------------------
SHIPPED_KAPTON_UM, SHIPPED_KAPTON_EPS = 50.0, 3.5
SHIPPED_GLUE_SUPPLIED_UM, SHIPPED_GLUE_EPS = 25.0, 3.2
SHIPPED_PAD_CU_UM = 26.0
PAD_SIZE_UM, PAD_PITCH_UM = 680.0, 780.0
# glue over the pad face: the supplied 25 um, less the volume of the channels between the pads (18.76 um)
SHIPPED_GLUE_OVER_PAD_UM = SHIPPED_GLUE_SUPPLIED_UM - (1.0 - (PAD_SIZE_UM / PAD_PITCH_UM) ** 2) * SHIPPED_PAD_CU_UM
SHIPPED_CPRIME_F_M2 = 4.985e-7   # the value the study used (formula gives 4.9848e-7)

# ---- production insulator (stackup_3498A/README.md; MX17_Geant constants.py: PROD_*) --------------
PROD_POLYIMIDE_UM, PROD_POLYIMIDE_EPS = 25.0, (3.2, 3.5)
PROD_PREPREG_UM, PROD_PREPREG_EPS = 28.0, (3.2, 3.8)
PROD_PAD_CU_UM = 30.0
_CHANNEL_FILL_UM = (1.0 - (PAD_SIZE_UM / PAD_PITCH_UM) ** 2) * PROD_PAD_CU_UM   # 7.2 um


def d_eff_shipped_um():
    return EPS_REF * (SHIPPED_KAPTON_UM / SHIPPED_KAPTON_EPS
                      + SHIPPED_GLUE_OVER_PAD_UM / SHIPPED_GLUE_EPS)


def d_eff_prod_um(eps_polyimide, eps_prepreg, fill_channels):
    t_pp = PROD_PREPREG_UM - (_CHANNEL_FILL_UM if fill_channels else 0.0)
    return EPS_REF * (PROD_POLYIMIDE_UM / eps_polyimide + t_pp / eps_prepreg)


def cprime_from_deff(d_eff_um):
    return EPS0 * (1.0 / GAP_M + EPS_REF / (d_eff_um * 1e-6))


class Case:
    def __init__(self, name, label, d_eff_um, cprime=None, note=''):
        self.name, self.label, self.d_eff_um, self.note = name, label, d_eff_um, note
        self.cprime = cprime if cprime is not None else cprime_from_deff(d_eff_um)

    @property
    def ratio(self):
        return self.cprime / SHIPPED_CPRIME_F_M2

    @property
    def pad_share(self):
        """Pad share of the sheet capacitance, (eps/d_eff)/(1/g + eps/d_eff). Equal to S(0)/C(0)
        of the prompt sum rule for a continuous sheet (0.882 for the shipped stack)."""
        a, b = 1.0 / GAP_M, EPS_REF / (self.d_eff_um * 1e-6)
        return b / (a + b)


CASES = {
    'shipped': Case('shipped', 'shipped (Kapton 50 + glue 18.8 um)', d_eff_shipped_um(),
                    cprime=SHIPPED_CPRIME_F_M2),
    'prod_central': Case('prod_central', 'production, central', d_eff_prod_um(3.5, 3.5, False)),
    'prod_c_low': Case('prod_c_low', 'production, smallest c\'', d_eff_prod_um(3.2, 3.2, False)),
    'prod_c_high': Case('prod_c_high', 'production, largest c\'', d_eff_prod_um(3.5, 3.8, True)),
}
ORDER = ['shipped', 'prod_c_low', 'prod_central', 'prod_c_high']

# ---- named input: the pad-plane capture fraction -------------------------------------------------
CAPTURE = 0.85                   # W2 solver of the shipped insulator (0.842-0.853)
CAPTURE_W1 = 0.665               # W1 (grounded inter-pad gaps), kept for the sensitivity
# Converged static solve of the prompt capture for each stack (V6, Richardson limit of 10 and 5 um
# cells; PRODUCTION_INSULATOR_2026-12-14.md Table 2). prod_c_low is the solver's "thick" corner and
# prod_c_high its "thin" corner. Before these solves we scaled CAPTURE with the pad share of c'
# (0.868 / 0.876 / 0.889), which overestimated the change.
CAPTURE_V6 = dict(shipped=0.8530, prod_c_low=0.8501, prod_central=0.8600, prod_c_high=0.8750)
CAPTURE_SENSITIVITY = {k: CAPTURE * CAPTURE_V6[k] / CAPTURE_V6['shipped'] for k in CASES}

# ---- the sheet diffusion --------------------------------------------------------------------------
RHO_S_FROZEN_MOHM = 2.0          # the frozen choice of the study
RHO_S_BAND_MOHM = (1.42, 2.56)   # T2b band for the shipped c' (RESPONSE_SIM_PLAN section 3, T14)
# T2b redone with the W1 kernels of each production stack (PRODUCTION_INSULATOR_2026-12-14.md Table 4).
# The c' scaling of the shipped band (1.10-1.98 central) agrees with the redo to 3-5 %.
RHO_S_BAND_REDO_MOHM = dict(prod_c_low=(1.24, 2.21), prod_central=(1.14, 2.04), prod_c_high=(0.98, 1.74))
ESL_LEN_M = 0.412                # strips are bused at both y-ends only


def diffusivity_shipped():
    return 1.0 / (RHO_S_FROZEN_MOHM * 1e6 * SHIPPED_CPRIME_F_M2)


def sheet(case, hold='D'):
    """rho_s, D and the drain time for one case.

    hold='D':   the data fix D = 1/(rho_s c'); rho_s scales as 1/c' (band too).
    hold='rho': rho_s stays 2 MOhm/sq and D follows c'.
    """
    import math
    c = CASES[case].cprime
    if hold == 'D':
        d = diffusivity_shipped()
        rho = 1.0 / (d * c) / 1e6
        band = RHO_S_BAND_REDO_MOHM.get(case, tuple(b * SHIPPED_CPRIME_F_M2 / c for b in RHO_S_BAND_MOHM))
    elif hold == 'rho':
        rho = RHO_S_FROZEN_MOHM
        d = 1.0 / (rho * 1e6 * c)
        band = RHO_S_BAND_MOHM
    else:
        raise ValueError(hold)
    tau = ESL_LEN_M ** 2 / (math.pi ** 2 * d)
    return dict(rho_s_MOhm=rho, rho_s_band_MOhm=band, D_m2_s=d, tau_drain_s=tau, hold=hold)


def check_against_mx17_geant(root='/home/dylan/CLionProjects/MX17_Geant'):
    """Compare the values above with response/common/constants.py. Returns a dict, or None when the
    repository is not there (laptop, lxplus)."""
    if not os.path.isdir(root):
        return None
    sys.path.insert(0, root)
    try:
        from response.common import constants as K
    finally:
        sys.path.pop(0)
    # The shipped values are read from the named stack when the solver has one, so that this check
    # does not depend on which stack is the solver's default.
    if hasattr(K, 'get_stack'):
        st = K.get_stack('shipped')
        c_ship, d_ship = st.c_prime(), st.d_eff_um()
    else:
        c_ship, d_ship = K.c_prime(), K.insulator_d_eff_m() * 1e6
    out = dict(cprime_shipped=(c_ship, CASES['shipped'].cprime),
               d_eff_shipped_um=(d_ship, CASES['shipped'].d_eff_um),
               prod_central_d_eff_um=(K.prod_insulator_d_eff_um(False, 3.5, 3.5), CASES['prod_central'].d_eff_um),
               prod_central_cprime=(K.prod_c_prime(False, 3.5, 3.5), CASES['prod_central'].cprime),
               prod_c_low=(K.prod_c_prime(False, 3.2, 3.2), CASES['prod_c_low'].cprime),
               prod_c_high=(K.prod_c_prime(True, 3.5, 3.8), CASES['prod_c_high'].cprime))
    for k, (a, b) in out.items():
        tol = 2e-4 if k == 'cprime_shipped' else 1e-6   # 4.985e-7 is the rounded value the study used
        assert abs(a / b - 1) < tol, (k, a, b)
    return {k: dict(mx17_geant=a, here=b) for k, (a, b) in out.items()}


if __name__ == '__main__':
    for k in ORDER:
        c = CASES[k]
        s = sheet(k)
        s2 = sheet(k, 'rho')
        print(f'{k:13s} d_eff {c.d_eff_um:5.2f} um  c\' {c.cprime*1e6:.4f} uF/m2  x{c.ratio:.3f}  '
              f'pad share {c.pad_share:.3f}  capture~{CAPTURE_SENSITIVITY[k]:.3f}  '
              f'holdD: rho_s {s["rho_s_MOhm"]:.2f} band {s["rho_s_band_MOhm"][0]:.2f}-{s["rho_s_band_MOhm"][1]:.2f} '
              f'tau {s["tau_drain_s"]*1e3:.1f} ms | holdRho: D {s2["D_m2_s"]:.3f} tau {s2["tau_drain_s"]*1e3:.1f} ms')
    print(check_against_mx17_geant())
