"""size.py -- neutrons per energy decade and CPU of the existing 3He room campaign, to size a run with new metal"""
from anas import *
J=ana.jobs([H3+'room/condor/nplate.sub']); n=defaultdict(int); k=defaultdict(int)
for t,j in J.items():
    if t.startswith('nph_'): n[j['lo']]+=j['n']; k[j['lo']]+=1
for l in sorted(n): print(f'{l:g}',n[l],k[l])
print('total',sum(n.values()))
