"""NOTE trg3 has NO liquid (trigger/pulses holds wall and plastic only): the zero rows of beam data are empty input, use liq2.py.
Liquids: share of triggers (P >= 3.3 MeV) with a liquid pulse behind, by plastic energy; late (40-76 ms), early (5-8 ms, accidentals out), cosmics; simulation: share with liquid deposit above a threshold."""
from topo import *; from q2a import cal
S=[]
for F in sorted(glob.glob('trg3/*_224???.parquet')):
    if int(F[-14:-8])<224582: continue
    d=cal(pd.read_parquet(F)); S.append(d[d.hw&(d.P>=3.3)&(d.ctl==0)])
S=pd.concat(S); c=pd.concat([pd.read_parquet(f'trg/{r}.parquet') for r in range(224678,224688)]); c=c[c.ctl==0].copy()
for i in range(4): u,v=c[f'w{2*i+1}'],c[f'w{2*i+2}']; c[f'g{i}']=np.where((u>0)&(v>0),u+v,0)
c=cal(c); c=c[c.hw&(c.P>=3.3)]; e=[3.3,4.5,5.5,7,9,13.4]
for nm,x in(('late',S[(S.t>=40)&(S.t<76)]),('5-8 ms',S[(S.t>=5)&(S.t<8)]),('cosmics',c)):
    for a in range(4):
        z=x[x.arm==a]; print(nm,ARM[a],[f'{100*(q.l>0).mean():.1f}+-{100*((q.l>0).sum()+1)**.5/len(q):.1f}' for q in(z[(z.P>=u)&(z.P<v)] for u,v in zip(e[:-1],e[1:]))],'median mV',round(float(z.l[z.l>0].median()),1),'min',round(float(z.l[z.l>0].min()),1))
d,n=simE('b12m'); h=d[d.hw&(d.P>=3.3)]
for th in(.05,.2,.5,1,2): print('G4 12B liquid >',th,'MeV',[f'{100*(q.l>=th).mean():.1f}' for q in(h[(h.P>=u)&(h.P<v)] for u,v in zip(e[:-1],e[1:]))])
