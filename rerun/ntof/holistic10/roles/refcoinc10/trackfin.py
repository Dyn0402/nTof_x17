"""trackfin.py -- off-capsule tracks, neighbour plastics > .5 MeV: capture part of the data by |px|, explained (library .20 + one-photon part), missing, against one photon near (own Geant4: one + onen near) -> trackfin.json"""
import sim,json,numpy as np,pandas as pd; rng=np.random.default_rng(2); pd.set_option('display.width',250)
q=pd.read_csv('split.csv'); r=pd.read_csv('../refcap10/data.csv'); r=r[(r.lo>=3)&(r.hi<=16)&(r.cl=='par')].groupby(['sel','arm'])[['raw','un','late','cap']].sum(); BN={(40,80):['b40','b60'],(80,160):['b80','b120'],(160,400):['b160','b240']}
def data(bins):
    t=w=v=0
    for b in bins:
        for a in'AC': f=r.loc[[(x,a) for x in BN[b]]].sum(); e=q[(q.win=='early')&(q.arm==a)&(q.lo==b[0])].iloc[0]; l=q[(q.win=='late')&(q.arm==a)&(q.lo==b[0])].iloc[0]; fl,fu=f.late/f.raw,f.un/f.raw; c=(e.Pnb-fl*l.Pnb-fu*.64)/(1-fl-fu); ec=np.hypot(e.ePnb,fl*l.ePnb)/(1-fl-fu); t+=c*f.cap; w+=f.cap; v+=(ec*f.cap)**2
    return t/w,v**.5/w,w
S=pd.DataFrame(sim.run('onen',NR=3)+sim.run('onen',NR=3,ehi=7.5)+sim.run('onen',NR=3,elo=7.5)); S.to_csv('sim_onen.csv',index=False); print(S[S.arms=='all arms'].to_string()); O={}
g=S[(S.arms=='all arms')&(S.E=='0-99')].set_index('tag'); mx=pd.read_csv('sim_mix.csv'); mx=mx[(mx['mode']=='mix')&mx.D.str.startswith('0-6')].set_index('tag')
for nm,bins,tg in(('all off',[(40,80),(80,160),(160,400)],'off'),('40-80',[(40,80)],'40-80'),('80-160',[(80,160)],'80-160'),('160-400',[(160,400)],'160-400')):
    c,e,w=data(bins); ph,eph=g.loc[tg,'P nb'],g.loc[tg,'e P nb']; n,k=g.loc[tg,'n'],g.loc[tg,'hitsPnb']; out=dict(data=c,e=e,tracks_per_pulse=w,one_photon=ph,e_one=eph,n_sim=int(n),hits=float(k))
    if nm=='all off':
        ex=.20+.5*ph; eex=np.hypot(.05,.5*eph+.05)                # explained: pairs of photons (library .20) + half the one-photon share (about half of its tracks come from photons > 5.5 MeV alone)
        F=1-1/np.clip(3.2+.6*rng.normal(size=20000),1.5,9); mm=(c+e*rng.normal(size=20000)-(1-F)*(ex+eex*rng.normal(size=20000)))/F; out.update(explained=ex,e_ex=eex,missing=float(np.median(mm)),e_mis=float(mm.std()),diff_sigma=float((np.median(mm)-ph)/np.hypot(mm.std(),eph)))
    O[nm]=out; print(nm,{a:(round(float(b),3)) for a,b in out.items()})
json.dump(O,open('trackfin.json','w'))
