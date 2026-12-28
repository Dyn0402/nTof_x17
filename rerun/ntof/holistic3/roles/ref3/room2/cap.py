import csv,gzip,os; from collections import defaultdict; src=open('sim.py').read().split("R='../../room/'")[0].split('"""',2)[2]; exec(src); R='../../room/'
for s,d,sub in (('b4h','var2','var2'),('w20','wrap','wrap'),('jn','july','july')):
    J=[l.split() for l in open(f'{R}condor/{sub}.sub')]; J=[f for f in J if len(f)==8 and f[1].isdigit() and f[0].rsplit('_',2)[0]==s]; ok=[f for f in J if os.path.exists(f'{R}eos/{d}/{f[0]}_tally.csv.gz')]; tot=defaultdict(int); V=defaultdict(float)
    for f in ok: tot[f[3],f[4]]+=int(f[1])
    for f in ok:
        w=N(float(f[3]),float(f[4]))/tot[f[3],f[4]]
        for r in csv.DictReader(gzip.open(f'{R}eos/{d}/{f[0]}_tally.csv.gz','rt')):
            b=int(r['tb'])
            if r['tag']=='setup' and r['name']!='World' and r['kind'] in '12' and 25<=b<=35: V[r['name'],r['mat'],int(r['Z'])]+=w*float(r['n'])*(.45 if b==35 else 1)
    print(s,sum(V.values())); [print('  ',k,round(v)) for k,v in sorted(V.items(),key=lambda q:-q[1])[:24]]
    H=sum(v for k,v in V.items() if k[2]==1); print('   H in set-up',round(H),'Al',round(sum(v for k,v in V.items() if k[2]==13)),'Cu',round(sum(v for k,v in V.items() if k[2]==29)),'Fe',round(sum(v for k,v in V.items() if k[2]==26)),'Cl',round(sum(v for k,v in V.items() if k[2]==17)))
