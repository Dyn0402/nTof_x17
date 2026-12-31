"""altest.py -- Geant4 11.4.1 (lxplus) against 11.4.3 (desktop): captures in the set-up without the hall, 4e6 neutrons of 1-30 meV each"""
import pandas as pd,glob
a=pd.concat([pd.read_csv(f) for f in glob.glob('out/al/al?_tally.csv')]); b=pd.concat([pd.read_csv(f) for f in glob.glob('out/al_77?_tally.csv.gz')])
def r(n,f):
    x,y=a[f(a)].n.sum(),b[f(b)].n.sum(); q=x/max(y,1); e=q*(1/max(x,1)+1/max(y,1))**.5; print(n,x,y,f'11.4.1/11.4.3 {q:.3f}+-{e:.3f} {(q-1)/e:+.1f}')
r('all Al capt',lambda d:(d.kind==1)&(d.Z==13)); r('capsule Al',lambda d:(d.kind==1)&(d.Z==13)&(d.name=='He3Cap_Al')); r('other Al',lambda d:(d.kind==1)&(d.Z==13)&(d.name!='He3Cap_Al')); r('H',lambda d:(d.kind==1)&(d.Z==1)); r('3He',lambda d:(d.kind==2)&(d.name=='He3Gas')); r('all capt',lambda d:d.kind==1)
