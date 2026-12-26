from fit import *
for t0 in(12,16,20,25): show(f'H 8.5-13 from {t0}',fitH(get((8.5,13),t0=t0)))
g=get((3.3,7.5),t0=25); print(g['nev'],g['cos'].sum(),g['acc'].sum())
for t0 in(20,25,30,35): g=get((3.3,7.5),t0=t0); show(f'L from {t0} n free',fitL(g)); show(f'L from {t0} n=5',fitL(g,n=5.)); show(f'L from {t0} const free',fitL(g,free_const=True))
