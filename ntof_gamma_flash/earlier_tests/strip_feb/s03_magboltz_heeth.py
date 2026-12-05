#!/usr/bin/env python3
"""s03_magboltz_heeth.py -- Magboltz drift velocity and longitudinal diffusion of He/C2H6 96.5/3.5 at the
February drift fields (6 mm gap: 1000 V -> 1.667 kV/cm, 500 V -> 0.833 kV/cm; plus a grid 300-3000 V/cm),
at 720.8 Torr (CERN, ~450 m) and 293.15 K. Run inside nTof_x17/garfield_sim/setup_garfield.sh.
Writes results/magboltz_heeth.json."""
import os, json, ctypes, time
import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True); ROOT.gErrorIgnoreLevel = ROOT.kError
assert ROOT.gSystem.Load('libGarfield') >= 0
HERE = os.path.dirname(os.path.abspath(__file__))
gas = ROOT.Garfield.MediumMagboltz()
gas.SetComposition('he', 96.5, 'c2h6', 3.5)
gas.SetTemperature(293.15); gas.SetPressure(720.8)
gas.SetFieldGrid(300., 3000., 12, True)
t0 = time.time(); gas.GenerateGasTable(5)
pts = []
for e in sorted(set(list(np.logspace(np.log10(300), np.log10(3000), 25)) + [833.33, 1666.67, 1333.3, 2500.0])):
    vx, vy, vz = ctypes.c_double(0.), ctypes.c_double(0.), ctypes.c_double(0.)
    gas.ElectronVelocity(0., 0., -e, 0., 0., 0., vx, vy, vz)
    dl, dt = ctypes.c_double(0.), ctypes.c_double(0.)
    gas.ElectronDiffusion(0., 0., -e, 0., 0., 0., dl, dt)
    pts.append(dict(E_Vcm=float(e), v_um_per_ns=float(vz.value * 1e4), dL_sqrtcm=float(dl.value), dT_sqrtcm=float(dt.value)))
json.dump(dict(gas='He/C2H6 96.5/3.5', p_torr=720.8, T_K=293.15, ncoll=5, minutes=(time.time() - t0) / 60, points=pts),
          open(os.path.join(HERE, 'results', 'magboltz_heeth.json'), 'w'), indent=1)
print('done', (time.time() - t0) / 60, 'min')
