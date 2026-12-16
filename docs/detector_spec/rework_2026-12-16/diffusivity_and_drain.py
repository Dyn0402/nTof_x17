#!/usr/bin/env python3
"""The charge spreading along the resistive strips: the value the simulations use against the value pass 1 measures.

D_eff   : rc_D_y of the pass-1 bundles (docs/PARAMETERS.md), the fitted spreading constant of the Y view.
D_sheet : 1 / (rho_s c'). The kernels give D_eff / D_sheet = 0.902 (production stack) and 0.881 (shipped stack)
          (MX17_Geant design/report/PRODUCTION_INSULATOR_2026-12-14.md, Table 3).
drain   : L^2 / (pi^2 D_sheet), strips held at both ends, L = 411.5 mm (gives the 17.1 ms quoted at D = 1.003 m2/s).
The simulations and the gamma-flash accounting use D_sheet = 1.003 m2/s (2 MOhm/sq on the shipped stack).
Usage: python3 docs/detector_spec/rework_2026-12-16/diffusivity_and_drain.py
"""
import math
L, SIM, CP = .4115, 1.003, .6437e-6
tau = lambda D: 1e3 * L ** 2 / math.pi ** 2 / D
print(f'simulations: D_sheet {SIM} m2/s, D_eff {.881 * SIM:.2f}, drain {tau(SIM):.1f} ms')
for ch, d in {'A': 3.8e-4, 'B': 5.1e-4, 'C': 4.6e-4, 'D': 6.8e-4, 'E (H4 beam)': 2.2e-4}.items():
    De = d * 1e3                                                  # mm2/ns -> m2/s
    Ds = De / .902
    print(f"{ch:12s} D_eff {De:.2f} m2/s, rho_s {1 / Ds / CP / 1e6:.1f} MOhm/sq, drain {tau(Ds):.0f} ms; "
          f'simulated spreading too fast by x{.881 * SIM / De:.1f}')
for r in (2.9, 4.0):                                          # pass-1 fit (A to D), probe
    print(f"rho_s {r} MOhm/sq: D_sheet {1 / (r * 1e6 * CP):.2f} m2/s, drain {tau(1 / (r * 1e6 * CP)):.0f} ms")
