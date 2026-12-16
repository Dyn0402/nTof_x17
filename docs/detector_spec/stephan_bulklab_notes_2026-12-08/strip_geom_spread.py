"""W1 Y-kernel spread at 1 MOhm/sq for the production central stack, with the resistive-strip geometry set from
the command line: width_um pitch_um [stack]. Deposit on a strip. Run from anywhere with the nTof_x17 venv:
    .venv/bin/python docs/detector_spec/stephan_bulklab_notes_2026-12-08/strip_geom_spread.py 486 780
Results of 2026-12-16 in strip_geom_spread_2026-12-16.jsonl (550/800 then 486/780; ~3.5 min each)."""
import sys, json, time
sys.path.insert(0, '/home/dylan/CLionProjects/MX17_Geant')
from response.common import constants as C
w_um, p_um = float(sys.argv[1]), float(sys.argv[2])
C.ESL_WIDTH_UM, C.ESL_PITCH_UM = w_um, p_um
C.ESL_WIDTH_M, C.ESL_PITCH_M = w_um*1e-6, p_um*1e-6
C.ESL_GAP_UM = p_um - w_um
C.N_ESL_PER_SUPER = int(round(C.SUPERPERIOD_UM / p_um))
assert abs(C.N_ESL_PER_SUPER * p_um - C.SUPERPERIOD_UM) < 1e-6
from response.solver import kernels as K          # imported after the patch
from response.solver import prod_insulator as PI
rho = 1e6
times = K.log_times(60)
st = C.get_stack(sys.argv[3] if len(sys.argv) > 3 else "prod3498A_central")
t0 = time.time()
sy, gy = K.y_kernels(rho, None, times, nx=3120, ny=512, verbose=False, stack=st)
import numpy as np
from response.solver import spread as SP
res = {}
for lab, x0 in (("strip_centre", C.SUPERPERIOD_M/2 - np.mod(C.SUPERPERIOD_M/2, C.ESL_PITCH_M)),
                ("strip_edge_in", C.SUPERPERIOD_M/2 - np.mod(C.SUPERPERIOD_M/2, C.ESL_PITCH_M) + 0.4*C.ESL_WIDTH_M)):
    ix = int(np.argmin(np.abs(sy.x - np.mod(x0, C.SUPERPERIOD_M))))
    G = gy[0][:, :, ix].astype(float) + gy[1][:, :, ix].astype(float)
    sig = SP.sigma_of_t(sy.y, G); sp, D = SP.fit_spread(times, sig)
    res[lab] = dict(x0_mm=x0*1e3, sigma_p_um=sp*1e6, D_fit=D, t_one_pitch_ns=SP.time_to_spread(sp, D)*1e9)
r = res["strip_centre"].copy(); r["other"] = res
r["D_exact"] = 1.0/(rho*st.c_prime()); r["D_ratio"] = r["D_fit"]/r["D_exact"]
r["band_MOhm"] = [230.0/r["t_one_pitch_ns"], 410.0/r["t_one_pitch_ns"]]
r.update(width_um=w_um, pitch_um=p_um, stack=sys.argv[3] if len(sys.argv) > 3 else "prod3498A_central",
         seconds=time.time()-t0)
print(json.dumps(r))
