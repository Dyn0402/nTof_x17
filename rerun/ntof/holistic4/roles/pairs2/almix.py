"""almix.py -- two electrons of one Al capture, from mixed singles of independent captures (captrk sim2, A and C). Upper estimate: no loss of multiplicity, energies must fit in one cascade: T1+T2 < 7.2 MeV. -> almix.csv"""
from simlib import *; D='/media/ucla/work/ntof_pass2/holistic4/captrk/sim2/'; b=sorted(f[:-6] for f in glob.glob(D+'al_*_n.txt')); d,N=read(b,seed=8); rng=np.random.default_rng(1); O=[]
for x,y,i,k in (('A','C',2,3),('C','A',3,2)):
    t=d[d.tr&d.trk&(d.arm==i)]; s=d[d.trk&d.wall&(d.arm==k)]; M=300000; u=t.iloc[rng.integers(0,len(t),M)].reset_index(drop=True); v=s.iloc[rng.integers(0,len(s),M)].reset_index(drop=True)
    j=pd.concat([u.add_suffix('1'),v.add_suffix('2')],axis=1); e=(j.ke1+j.ke2<7.2).to_numpy(); m=smear(j,'cos',0.,rep=1); r=len(s)/N; row=dict(trigger=x,tracked_triggers=len(t),second_per_1e3_captures=1e3*r,energy_ok=e.mean(),pair_per_trigger=r*e.mean())
    for q in('sig','sb'):
        for lo,hi in((100,110),(110,150),(150,180),(100,180)): row[f'{q}_{lo}_{hi}']=r*(e&m[q].to_numpy()&(m.open>lo)&(m.open<=hi)).mean()
    O.append(row)
O=pd.DataFrame(O); O.to_csv('almix.csv',index=False); print(O.T.to_string())
K={'8-12':(153669,167908,.85),'12-26':(728249,637339,.38),'26-76':(1286710,1064564,.04)}
for w,(a,c,f) in K.items(): print(w,{q:round(f*(a*O[q][0]+c*O[q][1]),2) for q in O.columns if q.startswith('s') and '_1' in q and 'per' not in q})
