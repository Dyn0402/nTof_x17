"""nv.py -- 27Al captures per neutron in the capsule for the Geant4 variants (run/<tag>_t0.root), 14-80 meV, against the ray trace at the same energies. -> nv.csv"""
import uproot,numpy as np,pandas as pd,sys,os; from capray import trace; R=os.path.expanduser('~/.claude/jobs/22d6414e/tmp/photons/run/'); O=[]
EB=np.array([.014,.02,.03,.045,.08])
from ear2_beam import flux; n,e=flux.per_pulse(); c=np.sqrt(e[1:]*e[:-1])
def ray(**k): return np.array([sum(trace(x,nr=6000,**k).sum()*w for x,w in zip(*(lambda E:(E,np.interp(E,c,n)/np.interp(E,c,n).sum()))(np.geomspace(lo*1.03,hi/1.03,4)))) for lo,hi in zip(EB[:-1],EB[1:])])
r0,r1=ray(),ray(scat=True); print('ray straight',(r0*1e4).round(2),'scatter = loss',(r1*1e4).round(2))
for t in sys.argv[1:]:
    q=uproot.open(R+t+'_t0.root')['EventTree'].arrays(['cap_x','cap_y','cap_z','weight','neutron_E_eV','al_primary_MeV'],library='pd'); nn=np.histogram(q.neutron_E_eV,EB)[0]; a=q[(q.al_primary_MeV>0)&(np.hypot(q.cap_x+15.2,q.cap_z+8.1)<24)&q.cap_y.between(-80,25)]; s=np.histogram(a.neutron_E_eV,EB,weights=a.weight)[0]; v=np.histogram(a.neutron_E_eV,EB,weights=a.weight**2)[0]; p=s/nn; O.append(dict(tag=t,N=len(q),caps=len(a),wmean=a.weight.mean(),tot=a.weight.sum()/len(q)*1e4,etot=(a.weight**2).sum()**.5/len(q)*1e4,**{f'{lo*1e3:.0f}-{hi*1e3:.0f}':x*1e4 for lo,hi,x in zip(EB[:-1],EB[1:],p)},nose=(a.weight*(a.cap_y<-55)).sum()/a.weight.sum(),ymed=a.cap_y.median()))
O=pd.DataFrame(O); O.to_csv('nv.csv',index=False); pd.set_option('display.width',220); print(O.round(4).to_string())
