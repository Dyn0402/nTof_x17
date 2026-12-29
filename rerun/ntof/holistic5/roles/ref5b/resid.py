"""resid.py -- residual of 3-7 MeV per time bin for three models; time exponent; edge position and spectral shape against time from the raw lists; pile-up."""
from fitb import *
T=M['T']; dt=np.diff(T); tc=np.sqrt(T[:-1]*T[1:]); A=np.load('raw.npz'); E=A['E']
print('T',T.round(1))
for lab,k in(('photons as Geant4 (H=1)',dict(H1=True)),('H common Fe',{}),('Al=1, others free per target, Fe',dict(al=1.,common=False)),('Al=1, others, Cl',dict(al=1.,common=False,src='Cl')),('H common Cl',dict(src='Cl'))):
    x,e,ch,n,O=fit(q=slice(3,9),**k); print(lab,'fitted from 3.6 ms, chi2',round(ch))
    for p in PER:
        d,m,z,c_=O[p]; r=(d-m)[:,4:].sum(1); s=np.sqrt(reb(C['V_'+p])[:,4:].sum(1)+(.03*d[:,4:].sum(1))**2); print('  ',p,'hard data-model/bin',r.round(1),'+-',s.round(1),'sum <3.6: %.0f = %.0f %% of data; >3.6: %.0f'%(r[:3].sum(),100*r[:3].sum()/d[:3,4:].sum(),r[3:].sum()))
print('--- lack = data - Geant4 (P,W=1, lead edge), hard, per ms; power law')
Q={}
for p in PER:
    d=reb(C['D_'+p])[:,4:].sum(1); g=M[p][0,0][:,:,:,4:].sum((0,1,3)); e=M['E_3He' if p=='3He' else 'E_none'][0,0][...,4:].sum((0,1,3)); l=d-g-e; s=np.sqrt(reb(C['V_'+p])[:,4:].sum(1)+M[p][0,1][...,4:].sum((0,1,3))+(.15*e)**2+(.03*d)**2); a=np.polyfit(np.log(tc),np.log(np.maximum(l/dt,1e-3)),1,w=(l/s).clip(.1)); Q[p]=l; print(p,'sum',l.sum().round(),(l/dt).round(1),'+-',(s/dt).round(1),'exponent %.2f'%a[0],'| Al dir/ms',(M[p][0,0][1,0][:,4:].sum(1)/dt).round(1))
print('ratio 3He/none',(Q['3He']/Q['none']).round(1),'B4C/none',(Q['B4C']/Q['none']).round(1))
print('--- edge of the 2.2 MeV line against time: E where the spectrum falls to half between 1.8 and 2.8 MeV (net of level at 3)')
def edge(h):
    c=(E[1:]+E[:-1])/2; top=h[(c>1.6)&(c<1.9)].mean(); lo=h[(c>2.8)&(c<3.2)].mean(); k=(c>1.75)&(c<2.9); y=(h[k]-lo)/(top-lo); x=c[k]; i=np.flatnonzero(y<.5)[0]; return x[i-1]+(y[i-1]-.5)/(y[i-1]-y[i])*(x[i]-x[i-1])
for p in PER:
    h=A[p].sum(0); q=float(A[p+'_q']); f=lambda a,b:h[:,int(round((a-.5)*10)):int(round((b-.5)*10))].sum(1); rng=np.random.default_rng(1); er=[np.std([edge(rng.poisson(h[i]*q)/q) for _ in range(40)]) for i in range(9)]
    print(p,'edge',[f'{edge(h[i]):.3f}+-{er[i]:.3f}' for i in range(9)],'\n   (5-7)/(3-5)',(f(5,7)/f(3,5)).round(3),'(7-9)/(3-7)',(f(7,9)/f(3,7)).round(3))
    r5=h.sum(1)/dt/8; r1=f(1,3)/dt/8; print('   rate per bar >.5 MeV per ms (7e12 p)',r5.round(1),' pile-up of two pulses within 30 ns, sum>3: < %.1f of %.0f hard pulses'%((r5*r1*3e-5*dt*8*2).sum(),f(3,7).sum()))
