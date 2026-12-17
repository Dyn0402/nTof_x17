"""s08_closure.py -- does the log-slope estimator return the attachment rate put into the forward model?
Model = Magboltz drift/diffusion/attachment (predict.current_field) x the measured bench template x 60 ns sampling."""
import sys, os, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.environ.get('PAPER1_ATTACH_DATA', os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper1_attach'))
sys.path[:0] = [os.path.join(REPO, 'rerun', 'sps_gasfit'), HERE]
import gasfit as G
import predict as P
import s02_slope as S
T = S.T
GAP = 28.6
Mo = G.Model('beam', 'air_merged', GAP, 0.0)
print('field  O2ppm  eta*v(in)/us   log-slope(out)/us   out-in')
for V in (700.5, 450.2, 275.0):
    E = V / (GAP / 10)
    for air in (0.0, 0.05, 0.1077, 0.15):
        comp = (1.60, air); gq = Mo.G(comp[0], comp[1], E)
        s, off = P.shaped(Mo.current(comp, E), None)
        y = np.interp(T, P.FINE + off + 650.0, s)
        ts, te = S.edges(y); t0 = ts + 350; t1 = (te - 300) if te else 3700.0
        r = S.rate(y, t0, t1)[0]
        print(f'{E:5.0f}  {air * 2095:5.0f}   {gq["etav"] * 1e3:6.3f}        {r:6.3f}          {r - gq["etav"] * 1e3:+.3f}    (start {ts:.0f}, end {te})')
