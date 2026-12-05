"""vdrift.py -- Magboltz electron drift velocity and longitudinal diffusion in He/C2H6 96.5/3.5 at the
February drift fields (the repo's gas table starts at 5 kV/cm). CERN pressure (450 m), 293.15 K.

    source /home/dylan/PycharmProjects/nTof_x17/garfield_sim/setup_garfield.sh && python3 vdrift.py [ncoll [E ...]]
(parts are merged into results/vdrift_he_eth.csv by hand: cat header + parts)
Output: results/vdrift_he_eth.csv
"""
import ctypes
import os
import sys

import ROOT
ROOT.gROOT.SetBatch(True)
import Garfield  # noqa: F401,E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'garfield_sim'))
import mm_config as cfg  # noqa: E402

FIELDS = [150, 200, 300, 417, 600, 727, 833, 1200, 1667, 2500]
if len(sys.argv) > 2:                      # vdrift.py NCOLL E1 E2 ... : one process per field, own csv
    FIELDS = [int(x) for x in sys.argv[2:]]
gas = ROOT.Garfield.MediumMagboltz()
gas.SetComposition('He', 96.5, 'C2H6', 3.5)
gas.SetTemperature(cfg.TEMP_K)
gas.SetPressure(cfg.PRESSURES['CERN_450m'])
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'vdrift_he_eth.csv')
if len(sys.argv) > 2:
    out = out.replace('.csv', '_' + '_'.join(sys.argv[2:]) + '.part.csv')
with open(out, 'w') as f:
    f.write('E_Vcm,v_cm_per_us,DL_sqrtcm,DT_sqrtcm\n')
    for E in FIELDS:
        gas.SetFieldGrid(E, E, 1, False)
        gas.GenerateGasTable(int(sys.argv[1]) if len(sys.argv) > 1 else 3, False)
        vx, vy, vz = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        gas.ElectronVelocity(0., 0., E, 0., 0., 0., vx, vy, vz)
        dl, dt = ctypes.c_double(), ctypes.c_double()
        gas.ElectronDiffusion(0., 0., E, 0., 0., 0., dl, dt)
        v = abs(vz.value) * 1000.0      # cm/ns -> cm/us
        f.write(f'{E},{v:.4f},{dl.value:.4f},{dt.value:.4f}\n')
        f.flush()
        print(E, v, dl.value, dt.value, flush=True)
