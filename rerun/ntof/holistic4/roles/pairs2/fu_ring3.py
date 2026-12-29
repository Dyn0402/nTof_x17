"""fu_ring.py -- E3: A-C pairs by distance of the vertex from the capsule axis, early (8-26 ms) and late (26-76 ms), region 129.1-164.5 deg and above; crossing model normalised to the side band 30-60 mm at 150-180 deg of the same slice (frozen), Al and 12B with the early efficiency of the second chamber -> fu_ring3.csv, cache/fu_mc.parquet"""
import simlib; from model3 import *; from lib import load; from scipy.stats import poisson
src=open('simlib.py').read().replace("pd.DataFrame(dict(open=","pd.DataFrame(dict(vax=np.where(b,vax,999.).astype('f4'),vy=v[:,1].astype('f4'),open="); ns={}; exec(src,ns); import model3 as model2; model2.smear=ns['smear']; sm=ns['smear']
RE=pd.read_csv('fu_eff.csv').set_index(['trigger','win']).rel_eff_second; R=model2.build(); J=R['X']; ac=J[~J.nbr].reset_index(drop=True); m=sm(ac,KIND,S0); eff={a:min(EFFD[a]/(.82*R['share'][a]),1.) for a in 'ABCD'}
d=load(); d=d[(d.w>=0)&(d.pair=='AC')&d.base].drop_duplicates(['run','sub','pid','inn','off']); o=pd.read_parquet('cache/pairs_off.parquet'); o=o[(o.pair=='AC')&(o.doca<20)&(o.vy.abs()<45)]
RG=[(0,10),(10,20),(20,30),(30,45),(45,60)]; AN=[(129.1,164.5),(164.5,180.)]; T2={(k,x):model2.twoe(R[k][0],R[k][1],R[k][2],x,y,rep=2 if k=='al' else 40) for k in ('b12','al') for x,y in ('AC','CA')}; O=[]
for s in range(3):
    wj=(ac.wt*spec(ac.T1.to_numpy(),F12[s])).to_numpy()[m.k]*m.w.to_numpy(); f=LIVE[s]/BOFF; W='%d-%d'%TW[s]
    def two(r,a):
        t=0
        for (k,x),z in T2.items():
            y='C' if x=='A' else 'A'; re=RE.get((x,W),1.); t+=(SHB if k=="b12" else SHC)[x,s]*K[x,s]*eff[y]*re*z.w[(z.vax>=r[0])&(z.vax<r[1])&(z.open>a[0])&(z.open<=a[1])].sum()
        return t
    cnt=lambda z,r,a:((z.vax>=r[0])&(z.vax<r[1])&(z.open>a[0])&(z.open<=a[1])).sum(); q=d[d.w==s]; bg=lambda r,a:cnt(q[q.off],r,a)*16/450+cnt(o,r,a)*f; mc=lambda r,a:wj[((m.vax>=r[0])&(m.vax<r[1])&(m.open>a[0])&(m.open<=a[1])).to_numpy()].sum(); S=((30,60),(150.,180.)); X=(cnt(q[q.inn],*S)-bg(*S)-two(*S))/mc(*S)
    for r in RG:
        for a in AN: O.append(dict(win=W,ring='%d-%d'%r,angle='region' if a[0]<130 else 'above',seen=cnt(q[q.inn],r,a),bg=bg(r,a),two_e=two(r,a),crossing=X*mc(r,a)))
O=pd.DataFrame(O); O['exp']=O.bg+O.two_e+O.crossing; O.to_csv('fu_ring3.csv',index=False); O['per']=np.where(O.win=='26-76','late','early'); g=O.groupby(['per','angle','ring'],sort=False)[['seen','exp','crossing','two_e','bg']].sum(); g['p_low']=poisson.cdf(g.seen,g.exp); g['p_high']=poisson.sf(g.seen-1,g.exp); print(g.round(3).to_string())
