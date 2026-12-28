"""chi2, height and offset of the disc for assumed diameters; systematic variants"""
from pose import *
for D in (56,58,60.5,63,66,70,75.6,83,90.7): fit(fixD=D)
for kw in (dict(PCD=263),dict(hin=12),dict(hin=25),dict(f0=2773,sf=1),dict(f0=2850,sf=1)): fit(fixD=60.5,**kw)
fit(fixD=75.6,sf=1000)
