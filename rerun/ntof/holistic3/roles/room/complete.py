"""complete.py -- every job of the baseline: files readable, unique seeds, volumes of the sheet in the tallies"""
import ana,uproot,gzip,csv,os
from collections import Counter
for d,s in(('eos/nplate','condor/nplate.sub'),('eos/b4n','condor/b4n.sub')):
    J=ana.jobs([s]); bad=[];sheet=Counter();nv=Counter();cl=0;w1=Counter()
    for t in J:
        try:
            cl+=uproot.open(f'{d}/{t}_clu.root')['clu'].num_entries; V={r['name'] for r in csv.DictReader(gzip.open(f'{d}/{t}_tally.csv.gz','rt'))}; assert os.path.getsize(f'{d}/{t}_flu.csv')>100
            for v in V:
                if 'plate_out' in v or v.startswith(('wall_al_6_A','wall_al_6_B','wall_al_6_C','wall_al_7_D')): sheet[v]+=1
                if v.startswith('wall_al') or 'plate' in v: w1[v]+=1
        except Exception as e: bad.append((t,repr(e)[:80]))
    print(d,len(J),'jobs, unreadable',bad,'clusters',cl,'sheet volumes',dict(sheet),'| other wall Al',sorted(w1.items(),key=lambda x:-x[1])[:30])
    L=[l.split() for l in open(s)]; L=[f for f in L if len(f)==8 and f[1].isdigit()]; print('unique seeds',len({f[2] for f in L}),Counter((f[0].rsplit('_',1)[0],f[1]) for f in L))
