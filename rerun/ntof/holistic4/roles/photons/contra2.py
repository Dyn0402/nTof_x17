"""contra2.py -- Geant4 side of the contradiction: Al captures per neutron and tracked own-arm triggers per capture, ephys's sample (parts_pose_cap_moved) against captrk's"""
import json,glob,numpy as np,pandas as pd,sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/yields'); import lib as Y; from ear2_beam import flux
D='/media/ucla/work/ntof_pass2/'; J=[json.load(open(f))['C'] for f in glob.glob(D+'g4lib2/parts_pose_cap_moved/*.json')]; N=sum(j['N.sim'] for j in J); al=sum(j['cap.ncapture_wall_al'] for j in J)/20
g=pd.read_parquet(D+'holistic2/ephys/cache/g4sel_moved.parquet'); print('N',N,'Al captures/neutron 1meV-2eV %.3e'%(al/N),'w unique',np.unique(g.w.round(9))[:4],len(g)); w0=Y.Nn(1e-3,2.)/N; capP=al*w0; print('ephys Al captures per pulse, all times %.0f'%capP)
n,e=flux.per_pulse(); c=np.sqrt(e[1:]*e[:-1]); t=19.65/np.sqrt(2*c*1.602177e-19/1.674927e-27)*1e3; m=(c>.001)&(c<2.); sh=(n*t); f=lambda lo,hi:sh[m&(t>lo)&(t<hi)].sum()/sh[m].sum(); C=pd.read_csv('../captrk/capsflux.csv'); k0=(C.cap_per_ms*(C.hi-C.lo))[(C.lo>=8)&(C.hi<=12)].sum()/sh[(t>8)&(t<12)].sum()
print('neutrons per pulse 1meV-2eV: lib %.3e flux.py %.3e'%(Y.Nn(1e-3,2.),n[m].sum())); al_=g.cap.astype(str).str.contains('wall')
for lo,hi in((3,5),(5,8),(8,12)):
    ce=capP*f(lo,hi); cc=k0*sh[(t>lo)&(t<hi)].sum(); print(lo,hi,'captures: ephys %.0f captrk %.0f (x1.16 %.0f) ratio %.2f'%(ce,cc,cc*1.16,ce/cc),end=' | ')
    for a,z in(('A',20.28),('C',35.44)): u=g[(g.a==a)&al_&g.ms.between(lo,hi)]; print(a,'tracked/1e5 captures ephys %.1f captrk %.1f'%(u.w.sum()/ce*1e5,z),end=' ')
    print()
for a in 'AC': u=g[(g.a==a)&al_]; print(a,'all times',len(u),u.w.sum()/capP*1e5,'+-%.0f%%'%(100/len(u)**.5*1),'dca<30 share',(u.dca<30).mean())
