"""decades.py -- share of the captures at 1-20 ms made by beam neutrons below 2 eV, per group of parts (condor tallies). -> decades.csv"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/hard'); import csv,gzip,os,re; from lib import *; R=[]
def grp(n,mat):
    if re.match(r'pf_(chamber|joint_top|window)',n): return 'chamber, window flange'
    if n.startswith('photo_pipe_up'): return 'upper pipe'
    if n.startswith('photo_col'): return 'columns'
    if n.startswith('Mech_post') or n.startswith('Mech_') : return 'frame'
    if n in('photo_lift_block',) or n.startswith(('cab_rack','photo_stand','cab_stand','room_lift')): return 'rack, stand, lift'
    if n.startswith('GasFrame') or n.startswith('SupportPlate'): return 'chamber frames'
    return None
for per,(d,sub,pre) in dict(none=('nplate','nplate','npn'),B4C=('b4n','b4n','b4n'),**{'3He':('nplate','nplate','nph')}).items():
    J={t:j for t,j in ana.jobs([H3+f'room/condor/{sub}.sub']).items() if t.startswith(pre+'_')}; D=H3+f'room/eos/{d}/'; J={t:j for t,j in J.items() if os.path.exists(D+t+'_tally.csv.gz')}; n=defaultdict(int)
    for j in J.values(): n[j['lo']]+=j['n']
    c=defaultdict(float)
    for t,j in J.items():
        w=ana.npulse(j['lo'],j['hi'])/n[j['lo']]
        for r in csv.DictReader(gzip.open(D+t+'_tally.csv.gz','rt')):
            if r['kind']!='1' or not 25<=int(r['tb'])<=35: continue
            g=grp(r['name'],r['mat'])
            if g: c[g,j['lo']]+=w*float(r['n'])*(.45 if r['tb']=='35' else 1)
    for g in sorted({k[0] for k in c}): s=sum(v for k,v in c.items() if k[0]==g); R.append(dict(per=per,grp=g,cap=s,th=c[g,.001]/s,**{f'{l:g}':c[g,l]/s for l in sorted(n)[1:]}))
R=pd.DataFrame(R); R.to_csv('decades.csv',index=False); print(R.round(3).to_string())
