"""occ.py <h|n> -- tracks, strips and charge per chamber against time; plastic pulses for the anchor. -> occ_<t>.csv"""
import sys; from occlib import *
t=sys.argv[1]; g,d,N=load(t); print(N,len(g),len(d))
TB=np.array([0,.2,.5,1,1.42,2.6,4.5,7,10,15,22,33,50,100,200,400,1000.]); DT=np.diff(TB); ND=sum(1 for _ in range(4))
g=g[~g.s.isin([])].copy(); hv=g.pdg.abs()>1000; L=np.abs(g.b2-g.a2); el=g.pdg.abs()==11
g['cls']=np.where(hv,np.where(g.pdg==2212,'proton','ion'),np.where(el&(L>20),'e cross',np.where(el,'e short','other')))
g['su']=np.abs(g.b0-g.a0)/.78+4; g['sv']=np.abs(g.b1-g.a1)/.78+4; g['b']=np.digitize(g.t,TB)-1; g=g[(g.b>=0)&(g.b<len(DT))]
P=lambda x,w:np.array([(x*w).sum(),((x*w)**2).sum()**.5]); R=[]
for b in range(len(DT)):
    q=g[g.b==b]; T=DT[b]*4; r=dict(t0=TB[b],t1=TB[b+1])
    for c in('proton','ion','e cross','e short'): k=q.cls==c; r[c],r['e_'+c]=P(1.,q.W[k].to_numpy())/T; r['n_'+c]=int(k.sum())
    r['all'],r['e_all']=P(1.,q.W.to_numpy())/T; r['ke_per_us'],r['e_ke']=P(q.e.to_numpy()/26.,q.W.to_numpy())/T; r['strips_x']=(q.W*q.su).sum()/max(q.W.sum(),1e-9); r['strips_y']=(q.W*q.sv).sum()/max(q.W.sum(),1e-9)
    for s in('g','x'): r['share_'+s]=q.W[q.s==s].sum()/max(q.W.sum(),1e-9)
    R.append(r)
R=pd.DataFrame(R); rng=np.random.default_rng(2); e=d[d.det.isin([4,5])]; E=np.zeros(len(e)); a_=e.arm.to_numpy(); b_=e.det.to_numpy()-4; per={'h':'pre','n':'none'}[t]
for a in range(4):
    for b in(0,1): k=(a_==a)&(b_==b); n=f'{G[a]}{b+1}'; E[k]=sc.plastic_MeV(sc.smear_mV(e.e.to_numpy()[k],n,rng,period=per),n,period=per)[0]
h=np.digitize(e.t,TB)-1
for c in(1,3):
    R[f'pl{c}']=[e.W[(h==i)&(E>c)].sum()/8/DT[i] for i in range(len(DT))]; R[f'e_pl{c}']=[(e.W[(h==i)&(E>c)]**2).sum()**.5/8/DT[i] for i in range(len(DT))]
R.to_csv(f'../occ_{t}.csv',index=False); pd.set_option('display.width',250); print(R.round(3).T.to_string())
