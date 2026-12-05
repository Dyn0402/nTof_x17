"""configs.py -- the February 2026 configurations used by profile.py, charge.py and timeprof.py.

Each entry: key -> dict(run, gas, gap_mm, frame, dist_cm, target, drift_V, pickup sub-run (run, sub) or None,
note). The facts come from the logbook (feb26_logbook.txt) and the run table; the notes list the
simultaneous changes that matter for a comparison.

Mounting (all runs here): the chamber plane is vertical and faces the beam (front window toward the
beam axis); the beam travels upward. FEU 4 strips measure the vertical coordinate s4 (s4 increases
upward, orientation.py); FEU 5 strips measure the horizontal coordinate s5.
"""

CONF = {
    # ---- He/Eth 96.5/3.5, 6 mm gap, carbon frame (26 Feb - 1 Mar) ----
    'cf6_lead_55': dict(run='run_126', gas='He/Eth', gap_mm=6, frame='carbon', dist_cm=55, target='lead',
                        drift_V=1000, pickup=('run_127', 'resist_0V_drift_0V'),
                        note='27-28 Feb overnight; nBLMs installed; card grounding improved before run_125; '
                             'gas changed Ar/CO2 -> He/Eth at ~21:00, run_125 = 2 h flush'),
    'cf6_b4c_55': dict(run='run_128', gas='He/Eth', gap_mm=6, frame='carbon', dist_cm=55, target='B4C 2.5 mm',
                       drift_V=1000, pickup=('run_128', 'resist_0V_drift_0V'),
                       note='28 Feb 10:06-12:00; lead -> B4C access; n_TOF-DAQ DREAM cable plugged back'),
    'cf6_b4c_55b': dict(run='run_130', gas='He/Eth', gap_mm=6, frame='carbon', dist_cm=55, target='B4C 2.5 mm',
                        drift_V=1000, pickup=('run_128', 'resist_0V_drift_0V'),
                        note='28 Feb 12:37; Stephan circuit: FEU 5 connector 0 (x0) moved to FEU 6; control '
                             'of run_128 2.5 h later'),
    'cf6_b4c_20': dict(run='run_131', gas='He/Eth', gap_mm=6, frame='carbon', dist_cm=20, target='B4C 2.5 mm',
                       drift_V=1000, pickup=('run_131', 'resist_0V_drift_0V'),
                       note='28 Feb 14:56; moved 55 -> 20 cm, nBLMs removed; switch on one channel (X2 #16)'),
    'cf6_lead_20': dict(run='run_136', gas='He/Eth', gap_mm=6, frame='carbon', dist_cm=20, target='lead',
                        drift_V=1000, pickup=('run_136', 'resist_0V_drift_0V'), note='28 Feb 18:14'),
    'cf6_empty_20': dict(run='run_138', gas='He/Eth', gap_mm=6, frame='carbon', dist_cm=20, target='empty holder',
                         drift_V=1000, pickup=('run_138', 'resist_0V_drift_0V'),
                         note='28 Feb 20:28; low-pass filter after the switch'),
    'cf6_carbon_20': dict(run='run_139', gas='He/Eth', gap_mm=6, frame='carbon', dist_cm=20, target='carbon',
                          drift_V=1000, pickup=('run_139', 'resist_0V_drift_0V'),
                          note='1 Mar 00:05; carbon target "roughly aligned"'),
    # ---- 11 mm gap ----
    'cf11_carbon_20': dict(run='run_141', gas='He/Eth', gap_mm=11, frame='carbon', dist_cm=20, target='carbon',
                           drift_V=800, pickup=('run_141', 'resist_0V_drift_0V'),
                           note='1 Mar 17:00; detector opened to change the gap (mesh pulled up, "casualties"), '
                                'gas still flushing air'),
    # ---- He/Eth 30 mm, aluminium frame (4-7 Feb) ----
    'al30_none_20': dict(run='run_26', gas='He/Eth', gap_mm=30, frame='aluminium', dist_cm=20, target='none',
                         drift_V=600, pickup=('run_26', 'resist_0V_drift_0V'), note='4 Feb overnight'),
    'al30_lead_20': dict(run='run_27', gas='He/Eth', gap_mm=30, frame='aluminium', dist_cm=20, target='lead',
                         drift_V=600, pickup=('run_27', 'resist_0V_drift_0V'), note='5 Feb'),
    'al30_b4c_20': dict(run='run_30', gas='He/Eth', gap_mm=30, frame='aluminium', dist_cm=20, target='B4C',
                        drift_V=600, pickup=('run_30', 'resist_0V_drift_0V'), note='5 Feb overnight'),
    'al30_carbon_20': dict(run='run_33', gas='He/Eth', gap_mm=30, frame='aluminium', dist_cm=20, target='carbon',
                           drift_V=600, pickup=('run_33', 'resist_0V_drift_0V'),
                           note='6 Feb; HV grounding braid improved, He flow raised 3 -> 5 l/h'),
    # ---- He/Eth 6 mm, aluminium frame (21-23 Feb) ----
    'al6_carbon_20': dict(run='run_84', gas='He/Eth', gap_mm=6, frame='aluminium', dist_cm=20, target='carbon',
                          drift_V=1000, pickup=('run_84', 'resist_0V_drift_0V'), note='21 Feb; "probably still flushing"'),
    'al6_lead_20': dict(run='run_86', gas='He/Eth', gap_mm=6, frame='aluminium', dist_cm=20, target='lead',
                        drift_V=1000, pickup=('run_84', 'resist_0V_drift_0V'), note='21 Feb'),
    'al6_b4c_20': dict(run='run_88', gas='He/Eth', gap_mm=6, frame='aluminium', dist_cm=20, target='B4C 2.5 mm',
                       drift_V=1000, pickup=('run_88', 'resist_0V_drift_0V'), note='22 Feb'),
}


def sub(V, drift):
    return f'resist_{V}V_drift_{drift}V'
