"""h4e.py -- why do pure-12B samples at high energy live longer? constant free; per bar; dedicated / parasitic; measured constants"""
from h4b import *
for E in((7.5,8.5),(8.,13.),(9.,13.),(10.,13.),(13.,20.)):
    D=B.data(E=E,t=(20,79)); print(E,'cosmic Hz %.2f, 8Li Hz per window %.2f, counts at 20 / 78 ms %d %d; constant per ms: cosmic %.0f 8Li %.0f'%(cosf(E),11.3*fr(E),D['n'][0],D['n'][-1],cosf(E)*D['nb']*1e-3,11.3*fr(E)*D['x8']))
    show(f'  {E} base',t=(20,79),E=E,tail=False); show('  constant free',t=(20,79),E=E,tail=False,ea=50.); show('  from 30, constant prior',t=(30,79),E=E,tail=False)
E=(8.,13.); D0=B.data
for lab,kw in [('ded',dict(cls=(1,))),('par',dict(cls=(0,)))]+[(B_,dict(bars=[i])) for i,B_ in enumerate('A1 A2 B1 B2 C1 C2 D1 D2'.split())]:
    B.data=lambda **k:D0(**{**k,**kw}); of=B.OFF.copy()
    if 'bars' in kw: B.OFF[:]=0; B.OFF[kw['bars']]=of[kw['bars']]; k8=.125
    show('  >8 '+lab,t=(20,79),E=E,tail=False,a8=11.3*(.125 if 'bars' in kw else 1),ea=1.6*(.4 if 'bars' in kw else 1)); B.OFF[:]=of
B.data=D0
