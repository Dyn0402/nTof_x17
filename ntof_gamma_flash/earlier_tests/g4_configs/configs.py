"""The configurations simulated for the earlier n_TOF tests (Nov 2025, Feb 2026, May 2026).

Every configuration runs the hall model's station phase space (the July 2026 hall field plus the
particles in the beam, ../../g4/hall_ps_*) through MX17_Full_Geant (branch gamma-flash, build-cfg)
with the options below.  Two geometries:

  J4  the July 2026 setup: four chambers at 20.40/20.45 cm with SiPM walls, plastics and liquids.
  E1  the earlier tests: one chamber at the position of chamber A (sim arm 2), Micromegas module
      only (no SiPM wall, plastics or liquid), front face 20.45 cm from the beam axis unless --dist.

Gas names are the GasProperties keys.  Targets: capsule = the July 500 bar 3He capsule; empty = the
same vessel filled with air (the "carbon target" / empty carbon capsule of Feb and May);
none = air; Pb1 / B4C = a 50 mm radius disc at the capsule position (--slab).
"""

J4 = []
E1 = ['--arms', 'A', '--mm-only']
TGT = {'capsule': [], 'empty': ['--capsule-fill', 'Air'], 'none': ['--target', 'none'],
       'Pb1': ['--slab', 'Pb:1'], 'B4C': ['--slab', 'B4C:2.5']}

# name: (geometry, gas, target, extra options, description)
CONFIGS = {
    # ---- July geometry: reference, gap, gas, target, frame
    'J_ref':        (J4, 'ArIso9010', 'capsule', [], 'reference: July setup, 30 mm, Ar/iC4H10 90/10, 3He capsule'),
    'J_none':       (J4, 'ArIso9010', 'none', [], 'no target'),
    'J_drop6':      (J4, 'ArIso9010', 'capsule', ['--dropin', '6'], 'drop-in cathode 6 mm from the mesh'),
    'J_drop11':     (J4, 'ArIso9010', 'capsule', ['--dropin', '11'], 'drop-in cathode 11 mm'),
    'J_drop16':     (J4, 'ArIso9010', 'capsule', ['--dropin', '16'], 'drop-in cathode 16 mm'),
    'J_none_drop6': (J4, 'ArIso9010', 'none', ['--dropin', '6'], 'no target, drop-in 6 mm'),
    'J_empty':      (J4, 'ArIso9010', 'empty', [], 'empty capsule (air fill)'),
    'J_Pb1':        (J4, 'ArIso9010', 'Pb1', [], 'Pb disc 1 mm, r = 50 mm'),
    'J_B4C':        (J4, 'ArIso9010', 'B4C', [], 'B4C disc 2.5 mm, r = 50 mm'),
    'J_cframe':     (J4, 'ArIso9010', 'capsule', ['--frame-mat', 'CFRP'], 'carbon (CFRP) gas frame'),
    'J_cframe_all': (J4, 'ArIso9010', 'capsule', ['--frame-mat', 'CFRP', '--frame-mat-all'],
                     'CFRP gas frame, window flange and support plate'),
    'J_none_cframe': (J4, 'ArIso9010', 'none', ['--frame-mat', 'CFRP'], 'no target, CFRP gas frame'),
}
for g in ['HeEth', 'ArCO2', 'ArCF4', 'ArCF4Iso', 'ArCF4CO2', 'NeIso']:
    CONFIGS[f'J_gas_{g}'] = (J4, g, 'capsule', [], f'gas {g}, capsule')
    CONFIGS[f'J_none_gas_{g}'] = (J4, g, 'none', [], f'gas {g}, no target')

CONFIGS.update({
    # ---- single chamber (earlier tests)
    'E_ref':       (E1, 'ArIso9010', 'capsule', [], 'one chamber at A, MM only, capsule'),
    'E_none':      (E1, 'ArIso9010', 'none', [], 'one chamber, no target'),
    'E_d5':        (E1, 'ArIso9010', 'capsule', ['--dist', '5'], 'capsule, chamber 5 cm from the axis'),
    'E_d55':       (E1, 'ArIso9010', 'capsule', ['--dist', '55'], 'capsule, 55 cm'),
    'E_none_d5':   (E1, 'ArIso9010', 'none', ['--dist', '5'], 'no target, 5 cm'),
    'E_none_d55':  (E1, 'ArIso9010', 'none', ['--dist', '55'], 'no target, 55 cm'),
    'E_empty':     (E1, 'ArIso9010', 'empty', [], 'empty capsule'),
    'E_fplate':    (E1, 'ArIso9010', 'capsule', ['--front-plate', 'Al:2'], 'capsule, 2 mm Al plate 5 mm in front'),
    'E_none_fplate': (E1, 'ArIso9010', 'none', ['--front-plate', 'Al:2'], 'no target, 2 mm Al in front'),
    'E_bplate':    (E1, 'ArIso9010', 'capsule', ['--back-plate', 'Al:2'], 'capsule, 2 mm Al plate behind'),
    # Feb, He/Eth, "carbon target" = empty capsule, 20 cm
    'F_He_empty_30':      (E1, 'HeEth', 'empty', [], 'Feb: He/Eth, empty capsule, 30 mm, Al frame'),
    'F_He_empty_16':      (E1, 'HeEth', 'empty', ['--dropin', '16'], 'He/Eth, empty capsule, 16 mm'),
    'F_He_empty_11c':     (E1, 'HeEth', 'empty', ['--dropin', '11', '--frame-mat', 'CFRP'], 'He/Eth, empty, 11 mm, CFRP frame'),
    'F_He_empty_6c':      (E1, 'HeEth', 'empty', ['--dropin', '6', '--frame-mat', 'CFRP'], 'He/Eth, empty, 6 mm, CFRP frame'),
    'F_He_empty_6':       (E1, 'HeEth', 'empty', ['--dropin', '6'], 'He/Eth, empty, 6 mm, Al frame'),
    'F_He_B4C_6c':        (E1, 'HeEth', 'B4C', ['--dropin', '6', '--frame-mat', 'CFRP'], 'He/Eth, B4C, 6 mm, CFRP, 20 cm'),
    'F_He_B4C_6c_d55':    (E1, 'HeEth', 'B4C', ['--dropin', '6', '--frame-mat', 'CFRP', '--dist', '55'], 'same at 55 cm'),
    'F_He_Pb_6c':         (E1, 'HeEth', 'Pb1', ['--dropin', '6', '--frame-mat', 'CFRP'], 'He/Eth, Pb 1 mm, 6 mm, CFRP, 20 cm'),
    'F_He_Pb_6c_d55':     (E1, 'HeEth', 'Pb1', ['--dropin', '6', '--frame-mat', 'CFRP', '--dist', '55'], 'same at 55 cm'),
    'F_He_none_30':       (E1, 'HeEth', 'none', [], 'He/Eth, no target, 30 mm'),
    'F_He_B4C_30':        (E1, 'HeEth', 'B4C', [], 'He/Eth, B4C, 30 mm'),
    'F_ArCO2_B4C_30':     (E1, 'ArCO2', 'B4C', [], 'Ar/CO2 70/30, B4C, 30 mm'),
    'F_ArCO2_B4C_6':      (E1, 'ArCO2', 'B4C', ['--dropin', '6'], 'Ar/CO2, B4C, 6 mm'),
    'F_ArCF4_B4C_30':     (E1, 'ArCF4', 'B4C', [], 'Ar/CF4 90/10, B4C, 30 mm'),
    # Nov 2025: Ar/CF4/iC4H10 88/10/2, no target, 20 -> 5 cm
    'N_none_d20':         (E1, 'ArCF4Iso', 'none', [], 'Nov: Ar/CF4/iso, no target, 20 cm'),
    'N_none_d5':          (E1, 'ArCF4Iso', 'none', ['--dist', '5'], 'Nov: no target, 5 cm'),
    # May: Ar/CF4 90/10, 2 mm Al plate on Det-4 (30 mm), B4C in the beam
    'M_ArCF4_B4C_fplate': (E1, 'ArCF4', 'B4C', ['--front-plate', 'Al:2'], 'May: Ar/CF4, B4C, 2 mm Al in front'),
    'M_ArCF4_B4C_bplate': (E1, 'ArCF4', 'B4C', ['--back-plate', 'Al:2'], 'May: Ar/CF4, B4C, 2 mm Al behind'),
})


def args(name):
    geom, gas, tgt, extra, _ = CONFIGS[name]
    return list(geom) + ['-g', gas] + TGT[tgt] + list(extra)


def n_arms(name):
    return 1 if CONFIGS[name][0] is E1 else 4


def arm_index(name):
    """sim arms built: [2] for E1, [0, 1, 2, 3] for J4"""
    return [2] if CONFIGS[name][0] is E1 else [0, 1, 2, 3]
