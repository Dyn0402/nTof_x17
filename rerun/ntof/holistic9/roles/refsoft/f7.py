from lib import *
import pandas as pd
from ntof_calorimetry import scint_cal as sc
d=pd.read_parquet('../../holistic5/chain/dec_nph.parquet'); d=d[(d.A==28)&d.Z.isin([13,14])].reset_index(drop=True); rng=np.random.default_rng(6); A='DBAC'; a=d.arm.to_numpy()
# smeared energies
def sm(R=10):
    P=[];Wl=[]
    for r in range(R):
        for g in range(2):
            E=d[f'p{g}'].to_numpy(float)
            for i in range(4): k=(a==i)&(E>.05); P.append(np.c_[sc.plastic_MeV(sc.smear_mV(E[k],f'{A[i]}{g+1}',rng,period='prod'),f'{A[i]}{g+1}',period='prod')[0],d.w[k]/R,d.Z[k],np.full(k.sum(),2*'ABCD'.index(A[i])+g)])
        for g in range(4):
            E=d[f'g{g}'].to_numpy(float)
            for i in range(4): k=(a==i)&(E>.05); Wl.append(np.c_[sc.smear_wall_mV(E[k],f'{A[i]}{g+1}',rng)/sc.W.k[f'{A[i]}{g+1}'],d.w[k]/R,d.Z[k],np.full(k.sum(),4*'ABCD'.index(A[i])+g)])
    return np.concatenate(P),np.concatenate(Wl)
P,Wl=sm(); print('is photon only? share of Z=13/14 (beta emitter Al->Si: kind Z)')
c0=[idx(HL['Li']),idx(8.),idx(HL['Al']),idx(HL['m18']),idx(HL['Mn'])]
def meas(Y,bins,extra=None):
    o=[fit(Y(x,y)[OK],np.stack(c0,1)[OK],run[OK])[:2] for x,y in zip(bins[:-1],bins[1:])]; return np.array([p[2] for p,_ in o]),np.array([e[2] for _,e in o])
bB=np.round(np.arange(.6,2.41,.2),2); bW=np.round(np.arange(.3,2.11,.2),2); f=.96*.86
R={}
for nm,Y,bins,T in(('bars',Yb,bB,P),('walls',Yw,bW,Wl)):
    v,e=meas(Y,bins); R[nm]=(v,e)
    for s in(1.,):
        g=np.histogram(T[:,0]*s,bins,weights=T[:,1])[0]*f; print(nm); print(pd.DataFrame(dict(lo=bins[:-1],data=v,err=e,g4=g,ratio=v/g,er=e/g)).round(2).to_string())
    # scan of the scale (data E = s * sim E)
    o=[]
    for s in np.arange(.8,1.21,.02):
        g=np.histogram(T[:,0]*s,bins,weights=T[:,1])[0]*f; am=(v*g/e**2).sum()/(g*g/e**2).sum(); o.append((round(s,2),round(am,3),round((((v-am*g)/e)**2).sum(),1)))
    print('scale, amplitude, chi2 (%d bins)'%len(v),o)
# groups: per bar and per wall group ratio
print('per arm: bars 1-3 ratio, walls .5-1.2 ratio')
for i in range(4):
    p,e,_,_=fit(Yb(1,3,slice(2*i,2*i+2))[OK],np.stack(c0,1)[OK],run[OK]); q,u,_,_=fit(Yw(.5,1.2,slice(4*i,4*i+4))[OK],np.stack(c0,1)[OK],run[OK]); k=P[:,3]//2==i; g=P[k&(P[:,0]>1)&(P[:,0]<3),1].sum()*f; k=Wl[:,3]//4==i; h=Wl[k&(Wl[:,0]>.5)&(Wl[:,0]<1.2),1].sum()*f; print('ABCD'[i],'bars %.0f+-%.0f / %.0f = %.2f'%(p[2],e[2],g,p[2]/g),'walls %.0f+-%.0f / %.0f = %.2f'%(q[2],u[2],h,q[2]/h))
np.savez('f7.npz',P=P,Wl=Wl)
