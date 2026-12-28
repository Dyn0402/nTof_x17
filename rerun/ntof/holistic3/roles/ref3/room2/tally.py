"""tally.py -- captures and (n,charged) per nominal pulse at 1-20.3 ms in room's runs, by nuclide and place"""
import csv,gzip,os,sys,math; from collections import defaultdict; import numpy as np; exec(open('sim.py').read().split("R='../../room/'")[0].split('"""',2)[2])
R='../../room/'
for s,d,sub in (('jn','july','july'),('b4h','var2','var2'),('w20','wrap','wrap')):
    J=[l.split() for l in open(f'{R}condor/{sub}.sub')]; J=[f for f in J if len(f)==8 and f[1].isdigit() and f[0].rsplit('_',2)[0]==s]; ok=[f for f in J if os.path.exists(f'{R}eos/{d}/{f[0]}_tally.csv.gz')]; tot=defaultdict(int); T=defaultdict(float); V=defaultdict(float)
    for f in ok: tot[f[3],f[4]]+=int(f[1])
    for f in ok:
        w=N(float(f[3]),float(f[4]))/tot[f[3],f[4]]
        for r in csv.DictReader(gzip.open(f'{R}eos/{d}/{f[0]}_tally.csv.gz','rt')):
            b=int(r['tb'])
            if r['kind'] in '12' and 25<=b<=35: u=w*float(r['n'])*(.45 if b==35 else 1); T[r['kind'],int(r['Z']),int(r['A'])]+=u; V[r['kind'],int(r['Z']),r['name'][:26],r['mat'][:14]]+=u
    print('==',s,'neutrons on the gun at 1-20.3 ms arrival at 19.5 m',round(N(5.227e-9*(19.5/.0203)**2*1,5.227e-9*(19.5/.0010079)**2)))
    print({k:round(v) for k,v in sorted(T.items(),key=lambda q:-q[1])[:16]})
    for k,v in [q for q in sorted(V.items(),key=lambda q:-q[1]) if q[0][2][:5] not in ("fluka","World","photo")][:34]: print('   ',k,round(v))
