"""tshape.py -- time shape of the captures in the frame posts (1/v absorber next to the set-up), beam neutrons of all energies / below 2 eV, condor tallies; correction for the runs below 2 eV. -> tshape.csv"""
from anas import *; import gzip; R=[]
for per,(d,sub,pre) in dict(none=('nplate','nplate','npn'),B4C=('b4n','b4n','b4n'),**{'3He':('nplate','nplate','nph')}).items():
    J={t:j for t,j in ana.jobs([H3+f'room/condor/{sub}.sub']).items() if t.startswith(pre+'_')}; D=H3+f'room/eos/{d}/'; J={t:j for t,j in J.items() if os.path.exists(D+t+'_tally.csv.gz')}; n=defaultdict(int); c=defaultdict(float); v=defaultdict(float)
    for j in J.values(): n[j['lo']]+=j['n']
    for t,j in J.items():
        w=ana.npulse(j['lo'],j['hi'])/n[j['lo']]
        for r in csv.DictReader(gzip.open(D+t+'_tally.csv.gz','rt')):
            b=int(r['tb'])
            if r['kind']=='1' and 25<=b<=35 and re.match(r'Mech_|GasFrame|SupportPlate',r['name']): k=float(r['n']); c['all',b]+=w*k; v['all',b]+=w*w*k; c['th',b]+=w*k*(j['lo']<.01)
    for b in range(25,36): R.append(dict(per=per,tb=b,all=c['all',b],e=v['all',b]**.5,th=c['th',b]))
R=pd.DataFrame(R); R['corr']=R['all']/R.th; R.to_csv('tshape.csv',index=False); print(R.pivot(index='tb',columns='per',values='corr').round(3).to_string())
