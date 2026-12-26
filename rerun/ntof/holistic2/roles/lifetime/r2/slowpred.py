"""slowpred.py -- expected singles 60 min after the last pulse from 41Ar (chamber gas, gap gas, near air) and from 56Mn per 1 % manganese in the aluminium parts.
atoms per nominal pulse: simroom's Geant4 captures (alcap.csv; its Al captures reproduce the measured 28Al singles x 0.75 walls, 0.97 plastics) x cross-section shares; counts per decay: sim/<nuclide>_<part>_singles.csv; build-up index from the pulse list -> slowpred.csv"""
import numpy as np,pandas as pd,os; from pause2 import B,EP,EW
T=pd.read_csv('../../../holistic/simroom/alcap.csv').set_index('vol'); rng=np.random.default_rng(1)
g=lambda p:T[T.index.str.startswith(p)]; th=lambda p:g(p).room.sum(); ep=lambda p:g(p).roomhi.sum()
# share of argon in the captures of a gas: 90/10 Ar/iC4H10 (atoms: Ar .9, H 1.0, C .4); air: N 1.56, Ar .0093. sigma_0: 40Ar .66, H .3326, C .0035, N(n,g) .0747 b
sg=.9*.66/(.9*.66+1.*.3326+.4*.0035); sa=.0093*.66/(.0093*.66+1.56*.0747); print(f'argon share of captures: gas {sg:.2f}, air {sa:.3f}')
print('cross-check, mass x fluence: 4 x 6.17 l x 0.9 x 1.66 g/l = %.0f g argon x 9.95e-3 cm2/g x 80 n/cm2 = %.0f atoms'%(4*6.174*.9*1.66,4*6.174*.9*1.66*9.95e-3*80))
FM=.01*(13.3/54.94)/(.231/26.98); print(f'56Mn per 28Al for 1 % Mn: {FM:.3f}')
IDX={'41Ar':(.1821,.1535),'56Mn':(.2010,.1705)}   # decays per s at 60 min per atom made per pulse, 29 July / 6 August (slowact.py)
DJ={'28 atoms':0}; rows=[]
def bands(f,n):
    d=pd.read_csv(f,names='e a k c E'.split()); w=(d.k=='w').values; E=d.E*(1+np.where(w,.08,.06)*rng.normal(size=len(d))/np.sqrt(d.E)); return np.array([np.histogram(E[w if k==0 else ~w],(EW,EP)[k])[0][s].sum() for _,k,s in B])/n
J=[l.split() for l in open('dec.txt')]
for nuc,_,tag,lv,n,_s in J:
    f=f'sim/{nuc}_{tag}_singles.csv'
    if not os.path.exists(f) or os.path.exists(f.replace('_singles.csv','_t0.root')): print('missing',f); continue
    p=bands(f,int(n)); N=(th(lv)+ep(lv))*sg if tag in('gas','gap') else (T.loc['World'].room+T.loc['World'].roomhi)*sa if tag=='air' else (th(lv)+1.4*ep(lv))*FM; k='41Ar' if nuc=='Ar41' else '56Mn'
    rows.append(dict(nuclide=k,part=tag,atoms=N,walls_per_decay=p[:5].sum(),plastics_per_decay=p[5:].sum(),**{b[0]:N*IDX[k][1]*x for b,x in zip(B,p)}))
R=pd.DataFrame(rows); R.to_csv('slowpred.csv',index=False); pd.set_option('display.width',250); print(R.round(4).to_string())
D=pd.read_csv('../../ref_life/pause3.csv'); D=D[D.X=='56Mn'].set_index('band'); b=[x[0] for x in B]; w=1/D.e1**2; v=1/D.e2**2; m=(D.slow_Aug*w+D.slow_Jul*v)/(w+v); e=(w+v)**-.5
Q=R.groupby('nuclide')[b].sum().T; Q['data']=m; Q['err']=e; print(Q.round(2).to_string()); fac=np.r_[np.full(5,.75),np.full(4,.97)]
for x in('41Ar','56Mn'):
    if x in Q: P=Q[x]*fac; er=np.hypot(Q.err,.12*Q.data); a=(P*Q.data/er**2).sum()/(P**2/er**2).sum(); print(f'{x}: scale to data {a:.2f}+-{(P**2/er**2).sum()**-.5:.2f} (28Al factors in), shape chi2 {(((Q.data-a*P)/er)**2).sum():.1f}/8 (12 % per band allowed); walls {P[:5].sum():.2f} of {Q.data[:5].sum():.1f}, plastics {P[5:].sum():.2f} of {Q.data[5:].sum():.1f} Hz')
if {'41Ar','56Mn'}<=set(Q): X=np.c_[Q['41Ar']*fac,Q['56Mn']*fac]/er.values[:,None]; C=np.linalg.inv(X.T@X); p=C@X.T@(Q.data/er); print('both:',p,np.sqrt(np.diag(C)),'chi2',((Q.data/er-X@p)**2).sum())
