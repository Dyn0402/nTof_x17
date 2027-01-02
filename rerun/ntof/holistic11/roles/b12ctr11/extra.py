"""extra.py -- (1) room for extra carbon: fit capsule + mixture (floor+scattered TALYS) + one extra place (behind the bars, light guides, holders) ; (2) a wall loss as free parameter ; (3) neutron fluence that the atoms need, and its size against the beam -> extra.csv, fluence.csv"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('comp.py').read().split("T=pd.DataFrame(R)")[0])
X=sum(v*S[c] for c,v in MIX['floor+scattered TALYS'].items()); O=[]
for c in('behind','guide','holder'):
    M=np.c_[S['caps'].ravel(),X.ravel(),S[c].ravel()]; p,cov,chi,m=fit(M); O.append(dict(test='extra '+c,caps=p[0],scale=p[1],e_scale=cov[1,1]**.5,par=p[2],e_par=cov[2,2]**.5,chi2=chi))
    p,cov,chi,m=fit(M[:,[0,2]]); O.append(dict(test='only '+c,caps=p[0],scale=np.nan,par=p[1],e_par=cov[1,1]**.5,chi2=chi))
for l in(0,.02,.04,.06,.1,.2,.3,.35):
    def mv(s): return np.r_[[s[0]+l*s[1],(1-l)*s[1]]].ravel()
    M=np.c_[mv(S['caps']),mv(X)]; p,cov,chi,m=fit(M); O.append(dict(test='wall loss',caps=p[0],scale=p[1],e_scale=cov[1,1]**.5,par=l,chi2=chi))
p,cov,chi,m=fit(S['caps'].ravel()[:,None]); O.append(dict(test='capsule only',caps=p[0],chi2=chi)); O=pd.DataFrame(O); O.to_csv('extra.csv',index=False); print(O.round(3).to_string())
F='/media/ucla/work/ntof_pass2/holistic2/geant/field/'; Tt,Uu=pd.read_csv(F+'sigma_np.csv'),pd.read_csv(F+'sigma_np_tendl.csv'); s1=lambda E,Q:np.interp(E,Q.E_MeV,Q.sigma_mb); a=np.load('/media/ucla/work/ntof_pass2/holistic3/beamsim/source/S2_outside.npy'); a=a[(a['pdg']==2112)&(a['E']>13.6)]; d=(1965-1847)/np.maximum(a['uz'],.02); x=np.hypot(a['x']+a['ux']*d,a['y']+a['uy']*d); k=(x>35)&(x<60); a=a[k]; w=a['w']/np.maximum(a['uz'],.1); E=a['E'].astype(float); R=[]
kg=1e3/12*6.022e23
for n,Q in(('TALYS',Tt),('TENDL',Uu)):
    s=s1(E,Q); o=np.argsort(E); c=np.cumsum((w*s)[o])/(w*s).sum(); se=(w*s).sum()/w.sum(); R.append(dict(xs=n,sigma_eff_mb=se,E10=E[o][np.searchsorted(c,.1)],E50=E[o][np.searchsorted(c,.5)],E90=E[o][np.searchsorted(c,.9)],flu_needed=92*12/12/9.062/(kg*se*1e-27),flu_floor_only=(92-12)/9.062/(kg*se*1e-27)))
for E0 in(15,20,30,50,100): R.append(dict(xs=f'mono {E0} MeV TALYS',sigma_eff_mb=s1(E0,Tt),flu_needed=92/9.062/(kg*s1(E0,Tt)*1e-27)))
R=pd.DataFrame(R); R.to_csv('fluence.csv',index=False); print(R.round(2).to_string())
