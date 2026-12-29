"""dgD.py -- set-up of the digitiser for chamber D: holistic2/geant/dgc3.py with D's bundle, FEUs, gap and charge scale. Bundle g4_sim/bundles/D_sim (made on 23 December from pass1/bundles/pf/D_E2_beam by sim_bundle.py: kw 1, no bow, no maps)."""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/geant'); from dgc3 import *
H5='/media/ucla/work/ntof_pass2/holistic5/pairs3/'; os.environ['G4DIGI_OUT']=H5+'dig/tmp'; SIMB['D']=f'{P}/g4_sim/bundles/D_sim'; GAP['D']=26.7; G4['D']=0
