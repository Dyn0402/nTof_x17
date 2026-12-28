"""mclate3.py -- late 12B (45-78 ms): P(wall | plastic 3-9 MeV), pair spectrum and singles spectrum, with and without the rear sheet, against data; escale's curves and resolution (never the 1.2).
Outside 12B: (a) share of the hw triggers fixed at 15.4 +- 3 % (yield, measured with tracks), (b) share free, fitted to the spectra of plastic pulses without a wall pulse. Data energy scale f as a check. -> wall/late3_scan.csv"""
import glob,os,sys,numpy as np,pandas as pd
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import scint_cal as SC
CL=dict(caps=(['c0','c1'],100.),plastic=(['pl0'],2.0652),liquid=(['liq0'],3.3491),lsvessel=(['ves0'],1.2942),wall=(['wall0'],.94874),chamber=(['cham0'],.47058)); A='ABCD'; EB=np.array([2.5,3,3.6,4.4,5.2,6.4,7.2,8,10.]); K=(EB[:-1]>=3)&(EB[1:]<=9.01)
ed={a:[SC.edge(f'W{a}{g+1}') for g in range(4)] for a in A}
D=pd.read_parquet('wall/wds.parquet',columns=['arm','t','E','Eo','hit','acc'],filters=[('t','>=',45)]); D=D[(D.E>0)&(D.E>=D.Eo)]
def dat(f):
    h=lambda i,v:np.histogram(D.E[D.arm==i]*f,EB,weights=v[D.arm==i])[0]; n=pd.Series(1.,index=D.index); p=D.hit-D.acc; H=np.stack([h(i,n) for i in range(4)]),np.stack([h(i,p) for i in range(4)]); q=D[(D.E*f>=3)&(D.E*f<9)]; return (*H,[(q.hit-q.acc)[q.arm==i].sum()/(q.arm==i).sum() for i in range(4)]+[(q.hit-q.acc).sum()/len(q)],[(q.hit)[q.arm==i].sum()**.5/(q.arm==i).sum() for i in range(4)]+[q.hit.sum()**.5/len(q)])
def sim(sfx):
    R={}
    for c,(tags,w) in CL.items():
        N=0; L=[]
        for t in tags:
            f=f'wall/sim/{t}{sfx}_arms.parquet'
            if os.path.exists(f) and os.path.exists(f.replace('_arms.parquet','_skim.csv')): N+=pd.read_csv(f.replace('_arms.parquet','_skim.csv')).events[0]; L.append(pd.read_parquet(f))
        if not N: print('MISSING',c,sfx); return None
        d=pd.concat(L); rng=np.random.default_rng(3)
        for i,a in enumerate('DBAC'):
            q=d[d.arm==i]; p=np.stack([SC.smear_mV(q[k].to_numpy(),f'{a}{j+1}',rng) for j,k in enumerate(('pL','pR'))],1); E=np.stack([SC.plastic_MeV(p[:,j],f'{a}{j+1}')[0] for j in(0,1)],1).max(1); g=np.stack([SC.smear_wall_mV(q[f'g{j}'].to_numpy(),f'{a}{j+1}',rng) for j in range(4)],1); hit=(g>ed[a]).any(1); hw=hit&(p>[SC.edge(a+'1'),SC.edge(a+'2')]).any(1); m=(E>=3)&(E<9)
            R[c,a]=dict(n=np.histogram(E,EB)[0]/N*w,p=np.histogram(E[hit],EB)[0]/N*w,hw=hw.sum()/N*w,n39=m.sum()/N*w,p39=(m&hit).sum()/N*w,raw=np.histogram(E,EB)[0],rn=m.sum(),rp=(m&hit).sum())
    return R
if __name__=='__main__':
    RR={k:sim(s) for k,s in (('with sheet',''),('no sheet','n'))}; out=[]
    for name,R in RR.items():
        if R is None: continue
        ou=[c for c in CL if c!='caps']; print('=====',name); 
        for c in CL: n=sum(R[c,a]['rn'] for a in A); p=sum(R[c,a]['rp'] for a in A)/n; print(f"  {c:9s} P {p:.3f} +- {(p*(1-p)/n)**.5:.3f}",[round(R[c,a]['p39']/R[c,a]['n39'],3) for a in A],' hw triggers per 100 capsule decays (geant field) %.4f'%sum(R[c,a]['hw'] for a in A))
        C=sum(R['caps',a]['hw'] for a in A); O_=sum(R[c,a]['hw'] for c in ou for a in A)
        def mix(s): return {a:{k:R['caps',a][k]+s*sum(R[c,a][k] for c in ou) for k in('n','p','n39','p39')} for a in A}
        for f in (.96,.97,.98,.99,1.,1.01,1.02):
            dn,dp,PD,eD=dat(f); 
            def chi(s,pairs):        # per arm norm free; pairs: pair spectrum; else singles without wall relative to the pair norm
                M=mix(s); X=0
                for i,a in enumerate(A):
                    m=M[a]['p']; d=dp[i]; v=1/np.maximum(dn[i]*0+dp[i],1)+.03**2; b=(d/m/v)[1:].sum()/(1/v)[1:].sum(); X_=(((d/m/b-1)**2/v)[1:]).sum(); b=(d[1:].sum()/m[1:].sum())
                    if pairs: X+=X_
                    else: u=(dn[i]-dp[i])[1:]; mu=((M[a]['n']-M[a]['p'])*b)[1:]; X+=(((u-mu)**2)/(dn[i][1:]+(.05*mu)**2)).sum()
                return X
            ss=np.linspace(0,25,501); x=[chi(s,False) for s in ss]; j=int(np.argmin(x)); sb=ss[j]; shb=sb*O_/(C+sb*O_)
            for sh in (.124,.154,.184,shb):
                s=sh/(1-sh)*C/O_; M=mix(s); PM=[M[a]['p39']/M[a]['n39'] for a in A]
                tot=sum(PD_n*1. for PD_n in [0]); pm=sum(M[a]['p39'] for a in A)/sum(M[a]['n39'] for a in A)
                out.append(dict(geom=name,f=f,share=round(sh,3),fit=sh==shb,P_data=PD[4],P_A=PM[0],P_B=PM[1],P_C=PM[2],P_D=PM[3],P_sim=pm,ratio=PD[4]/pm,chi_pairs=chi(s,True),chi_nowall=chi(s,False),dA=PD[0],dB=PD[1],dC=PD[2],dD=PD[3]))
        s=.154/.846*C/O_; M=mix(s); dn,dp,_,_=dat(1.); d=dp.sum(0); m=sum(M[a]['p'] for a in A); print('  pair spectrum data/G4 at scale 1.0, 2.5-10 MeV:',(d/m/(d.sum()/m.sum())).round(3))
    o=pd.DataFrame(out); o.to_csv('wall/late3_scan.csv',index=False); print(o.round(3).to_string())
