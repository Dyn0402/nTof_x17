"""spec2.py -- absolute fit: 12B-part rates of plastic pulses with and without a wall pulse per arm and energy (pfit.csv, +-40 ns) = capsule (free per arm) + inner counters (one free number) + wall+chamber (fixed share) ; wall loss f; energy-scale shift of the data. Classes from second/wall/sim/*n (no wall condition). -> spec2.csv"""
import os,sys,numpy as np,pandas as pd,scint_cal as SC
from scipy.optimize import least_squares
N0='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/'; 
if os.environ.get('SCL','new')=='new': SC.P=pd.read_csv(N0+'escale/tables/plastic.csv').set_index('bar')
W='/media/ucla/work/ntof_pass2/holistic3/second/wall/sim/'; TG=dict(caps=['c0n','c1n'],plastic=['pl0n'],liquid=['liq0n'],lsvessel=['ves0n'],wall=['wall0n'],chamber=['cham0n']); CG=dict(plastic=9062.2,liquid=19611,lsvessel=7498.9); BE=np.array([3,3.6,4.4,5.5,7,9,14.]); L={0:'D',1:'B',2:'A',3:'C'}
_c={}
def classes(sh=1.):
    if sh in _c: return _c[sh]
    Q={}
    for c,tt in TG.items():
        N=0;D=[]
        for t in tt: N+=pd.read_csv(W+t+'_skim.csv').events[0]; D.append(pd.read_parquet(W+t+'_arms.parquet'))
        d=pd.concat(D); H=np.zeros((4,2,len(BE)-1)); hw=np.zeros(4)
        for a,l in L.items():
            x=d[d.arm==a]; i='ABCD'.index(l)
            for rep in range(4):
                r=np.random.default_rng([3,rep]); p=np.stack([SC.smear_mV(x[k].to_numpy(float),f'{l}{j+1}',r) for j,k in enumerate(('pL','pR'))],1); E=np.stack([SC.plastic_MeV(p[:,j],f'{l}{j+1}')[0] for j in(0,1)],1).max(1)*sh; g=np.stack([SC.smear_wall_mV(x[f'g{j}'].to_numpy(float),f'{l}{j+1}',r)/SC.edge(f'W{l}{j+1}') for j in range(4)],1).max(1)>1
                hw[i]+=(g&(p>[SC.edge(l+'1'),SC.edge(l+'2')]).any(1)).sum()/N/4; H[i,0]+=np.histogram(E[g],BE)[0]/N/4; H[i,1]+=np.histogram(E[~g],BE)[0]/N/4
        Q[c]=(hw,H)
    _c[sh]=Q; return Q
D=pd.read_csv('pfit.csv'); D=D[(D.win=='w40')&(D.arm!='all')&(D.E!='3-9')]; BN=['3-3.6','3.6-4.4','4.4-5.5','5.5-7','7-9','9-14']; Y=np.array([[[D[(D.arm==a)&(D.E==b)][c].iloc[0] for b in BN] for c in('N_wall','N_no')] for a in 'ABCD'])
raw=pd.concat([pd.read_parquet(f'wide_{i}.parquet',columns=['arm','t','E','Eo','x','ppp','f'],filters=[('t','>=',42)]) for i in(0,1)]); raw=raw[(raw.E>=raw.Eo)&(raw.t<79)]; PQ=raw.groupby('f').ppp.first().sum(); fl=np.exp(-42/29.14)-np.exp(-79/29.14)
mu=pd.read_csv('spec2_cos.csv') if os.path.exists('spec2_cos.csv') else None
Yr=np.stack([np.stack([np.histogram(raw.E[(raw.arm==a)&((raw.x>1)==(k==0))],BE)[0] for k in(0,1)]) for a in range(4)])/PQ/fl; e=np.sqrt(np.maximum(Yr*PQ*fl,1))/PQ/fl
def fit(sh=1.,comp=CG,wc=(.0072,.0571),f=1.,nb=5,verbose=False,data=Yr,cosm=True):
    Q=classes(sh); I=sum(v*Q[c][1] for c,v in comp.items())/sum(comp.values()); Ih=sum(v*Q[c][0] for c,v in comp.items())/sum(comp.values()); I=I.copy()
    def mod(p):
        cap=p[:4]; inn=p[4]; hc=sum(cap[i]*Q['caps'][0][i] for i in range(4)); hi=inn*Ih.sum(); tot=(hc+hi)/(1-sum(wc)); dw=wc[0]*tot/Q['wall'][0].sum(); dc=wc[1]*tot/Q['chamber'][0].sum(); M=cap[:,None,None]*Q['caps'][1]+inn*I+dw*Q['wall'][1]+dc*Q['chamber'][1]; M=np.stack([M[:,0]*f,M[:,1]+(1-f)*M[:,0]],1); return M,hi/tot,(hi/tot+sum(wc)),hc
    def res(p):
        M=mod(p)[0]; c=p[5:]; C=np.zeros_like(M) if not cosm else CO*1.
        d=(data-C-M)[:,:,:nb]; s=np.hypot(e,.03*M)[:,:,:nb]; return (d/s).ravel()
    r=least_squares(res,np.r_[np.full(4,700.),300.],x_scale=np.r_[np.full(4,700),300]); M,s,tot,hc=mod(r.x); return r,M,s,tot
CO=np.zeros_like(Yr)
if __name__=='__main__':
    # cosmics + flat: from the time fit (constant), here estimated as raw minus 12B part of pfit
    CO=np.clip(Yr-Y,None,None); CO[:,:,:]=np.minimum(CO,Yr*.5); CO=np.broadcast_to(CO.mean(0),CO.shape); print('flat part share of raw',(CO.sum(0)/Yr.mean(0).sum()/4).round(3).tolist()); R=[]
    for nm,k in dict(base={},loss976=dict(f=.976),scale97=dict(sh=.97),scale103=dict(sh=1.03),plastic=dict(comp=dict(plastic=1.)),liquid=dict(comp=dict(liquid=1.)),vessel=dict(comp=dict(lsvessel=1.)),wc_even=dict(wc=(.0336,.0085)),no_wc=dict(wc=(0,0)),three=dict(nb=3)).items():
        r,M,s,tot=fit(**k); P=M[:,0,:5].sum()/M[:,:,:5].sum(); R.append(dict(case=nm,chi2=2*r.cost,ndf=r.fun.size-5,inner=s,total=tot,capsA=r.x[0],capsB=r.x[1],capsC=r.x[2],capsD=r.x[3],inn=r.x[4],P=P))
        if nm in('base','liquid','vessel'): print(nm,'\n data-flat / model, wall (A-D)\n',((Yr-CO)/M)[:,0].round(2),'\n no wall\n',((Yr-CO)/M)[:,1].round(2))
    R=pd.DataFrame(R); R.to_csv('spec2.csv',index=False); print(R.round(3).to_string())
