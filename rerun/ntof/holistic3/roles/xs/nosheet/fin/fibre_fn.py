"""fibre_fn.py -- atoms and decays as a function of the fibre volume (cm3) in nose, barrel, shoulder, neck. Atoms: N_p = a_p V - b_p V^2, fitted to all profiles of prof_parts.csv. Hardware triggers per decay in part p: linear in V_p through the drawn capsule and the withdrawn May+July profile (accept_parts.csv); the other Geant4 samples test it. -> fibre_fn.csv, fibre_test.csv"""
import numpy as np,pandas as pd
PARTS=('nose','barrel','shoulder','neck'); T=pd.read_csv('prof_parts.csv'); V=T[['cm3_'+p for p in PARTS]].to_numpy(); N=T[['N_'+p for p in PARTS]].to_numpy(); co=[]
for i in range(4): co.append(np.linalg.lstsq(np.c_[V[:,i],-V[:,i]**2]/N[:,[i]],np.ones(len(V)),rcond=None)[0])
co=np.array(co); atoms=lambda v:co[:,0]*v-co[:,1]*np.asarray(v)**2
VM=np.array([2.114,4.870,2.421,2.177]); VD=V[0]                               # volumes of the May+July profile and of the drawn wrap
Q=pd.read_csv('accept_parts.csv').groupby(['case','part'],sort=False).acc1000.mean().unstack()[list(PARTS)]; A0=Q.loc['drawn'].to_numpy(); B=(Q.loc['meas'].to_numpy()-A0)/(VM-VD)
def acc(v): v=np.asarray(v,float); n=atoms(v); return (n*(A0+B*(v-VD))).sum()/n.sum()
def ratio(v,F0=float(__import__('os').environ.get('M0','970'))): v=np.asarray(v,float); return F0*acc(VD)/acc(v)/atoms(v).sum()
if __name__=='__main__':
    F=pd.DataFrame(dict(part=PARTS,drawn_cm3=VD,atoms_per_cm3=co[:,0],minus_per_cm3sq=co[:,1],triggers_per_1000_decays_drawn=A0,change_per_cm3=B)); F.to_csv('fibre_fn.csv',index=False); print(F.round(3).to_string())
    T['N_function']=[atoms(v).sum() for v in V]; T['acc_function_vs_drawn']=[acc(v)/acc(VD) for v in V]; T['measured_decays']=float(__import__('os').environ.get('M0','970'))/T.acc_function_vs_drawn; T['ratio']=T.measured_decays/T.N; print(T[['case','N','N_function','acc_function_vs_drawn','measured_decays','ratio']].round(3).to_string())
    D=pd.read_csv('decays12.csv'); D=D[D.E=='hw'].groupby('case').acc1000.mean(); E=pd.read_csv('decays12.csv'); E=E[E.E=='hw'].groupby('case').acc_err.agg(lambda e:(e**2).sum()**.5/4); K=dict(pubd='(d) published, 25.0 mm, 0.5 Al + 1.2 fibre')
    r=[dict(case=c,geant4=D[c]/D['drawn'],err=np.hypot(E[c]/D[c],E['drawn']/D['drawn']),function=T.set_index('case').acc_function_vs_drawn[K[c]]) for c in K if c in D]; import prof12 as p12,final12 as f12; r+=[dict(case=c,geant4=D[c]/D['drawn'],err=np.hypot(E[c]/D[c],E['drawn']/D['drawn']),function=acc(p12.volume(f12.get(c),f12.CASE[c][0]))/acc(VD)) for c in ('A2','B2') if c in D]; r=pd.DataFrame(r); r.to_csv('fibre_test.csv',index=False); print(r.round(3).to_string()); T.to_csv('cases12.csv',index=False)
