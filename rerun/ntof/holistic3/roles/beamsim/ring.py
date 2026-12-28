"""ring.py -- fast-beam profile (12B-weighted) at the capsule by attenuated rays through the real collimator material (no scattering; hall_g4 shows it is < 0.3 % inside r = 22 mm), for several bores and alignments, and the 12B in the wrap for each, relative to the black-collimator profile used by role yield. -> ring.csv"""
import sys,glob,os; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic2/yield','/home/dylan/PycharmProjects/nTof_x17']
import numpy as np,pandas as pd; W='/media/ucla/work/ntof_pass2/holistic3/beamsim/'; os.chdir('/media/ucla/work/ntof_pass2/holistic2/yield')
import geom; from fold import shapes; S=shapes(); os.chdir(W)
from ear2_beam import optical_transport as O; import flux_compare as X
E0=np.array([5,10,14,20,30,40,60,80,100,200,1000.]); FE=np.array([3.6,3.0,2.6,2.2,2.25,2.4,2.4,2.1,1.9,1.35,1.2]); CC=np.array([1.2,1.2,1.33,1.45,1.2,1.08,.80,.64,.52,.32,.32]); HH=np.array([1.6,.94,.69,.48,.31,.22,.14,.105,.076,.043,.04])  # total cross sections, barn, ENDF-type values
sFe=lambda E:np.interp(E,E0,FE)*8.0/55.85*.6022; sPE=lambda E:np.interp(E,E0,CC)*.8649/12.*.6022+np.interp(E,E0,HH)*.1351/1.008*.6022; sB4C=lambda E:np.interp(E,E0,CC)*2.4/11.05*.6022*1.0
A0=[(1513.2,3.5),(1703.2,1.84),(1763.2,1.34),(1783.2,1.26),(1793.2,1.17),(1803.2,1.09),(1813.2,1.09)]
def segs(kind,rx=1.09):
    A=[(z,r*(rx/1.09 if r<1.3 else 1)) for z,r in A0]; out=[]
    for (z0,r0),(z1,r1) in zip(A[:-1],A[1:]):
        if kind=='wide' : out.append((z0,z1,r0,r0) if z0>1700 else (z0,z1,r0,r1))
        elif kind=='narrow': out.append((z0,z1,r1,r1) if z0>1700 else (z0,z1,r0,r1))
        else: out.append((z0,z1,r0,r1))
    return out
fs=sorted(glob.glob('/media/ucla/work/nTof_x17/gamma_flash/fluka/ph4/*EAR2.bin')); d=np.concatenate([(lambda x:x[(x['ij']==8)&(x['E']>.0136)&(x['E']<1.)])(np.fromfile(f,O.DT)) for f in fs])
E=d['E']*1e3; b=np.geomspace(13.6,1000,20); c=np.sqrt(b[1:]*b[:-1]); num=lambda y:np.array([(np.nan_to_num(y)*X.dl)[(X.ec>=lo*1e6)&(X.ec<hi*1e6)].sum() for lo,hi in zip(b[:-1],b[1:])]); k=num(X.F['published file'])/num(X.F['dump 4.5.1 optical (ours)'])
W0=d['w']*np.interp(E,c,k)
def profile(L=19.475,kind='cone',rx=1.09,black=False,off1=(0,0),off2=(0,0),shape='TALYS-1.6',b4c=False,n=60,seed=1,hi=1e4,dsrc=(0,0)):
    rng=np.random.default_rng(seed); g=np.arange(-45,46); H=np.zeros((90,90)); wt=W0*np.interp(E,*S[shape],left=0,right=S[shape][1][-1])*(E<hi); Lc=L*100
    px=(d['x']+10.8+dsrc[0]).astype(float); pz=(d['z']-9.86+dsrc[1]).astype(float); py=d['y'].astype(float); SG=segs(kind,rx); sf,sp,sb=sFe(E),sPE(E),sB4C(E)
    for _ in range(n):
        r=3.2*np.sqrt(rng.random(len(px))); a=2*np.pi*rng.random(len(px)); qx,qz=r*np.cos(a),r*np.sin(a); T=np.zeros(len(px))
        at=lambda z:(px+(z-py)/(Lc-py)*(qx-px),pz+(z-py)/(Lc-py)*(qz-pz))
        ok=np.ones(len(px),bool)
        for z in(758.2,858.2): u,v=at(z); ok&=np.hypot(u-off1[0],v-off1[1])<10
        if black:
            for z,R in A0: u,v=at(z); ok&=np.hypot(u-off2[0],v-off2[1])<=R*(rx/1.09 if R<1.3 else 1)
        else:
            for z0,z1,r0,r1 in SG:
                m=max(4,int((z1-z0)/4)); zz=z0+(np.arange(m)+.5)*(z1-z0)/m; mat=sf if z1<1715 else (sb if b4c and z0>1770 else sp)
                for z in zz: u,v=at(z); T+=mat*(z1-z0)/m*(np.hypot(u-off2[0],v-off2[1])>r0+(r1-r0)*(z-z0)/(z1-z0))
        H+=np.histogram2d(qx*10,qz*10,[g,g],weights=wt*ok*np.exp(-T))[0]
    return H
def carbon(H,off=(10.,4.5),ax=-.019,az=.113): geom.z={'q':H/H.sum()}; return geom.column(ax=ax,az=az,off=off,key='q')[0]
if __name__=='__main__':
    rows=[]; c0={}
    P=[('black (role yield)',dict(black=True)),('real material, smooth cone',{}),('real, wide steps',dict(kind='wide')),('real, narrow steps',dict(kind='narrow')),('real, wide steps, B4C 2.4 g/cc in the last 40 cm',dict(kind='wide',b4c=True)),('exit 20.0 mm (FLUKA) instead of 21.8',dict(rx=1.0)),('exit +0.2 mm radius',dict(rx=1.11)),
       ('first collimator (-14,-11) mm (survey 2017)',dict(off1=(-1.4,-1.1))),('second collimator 2 mm off as a block',dict(off2=(.2,.2))),('L = 19.35 m',dict(L=19.35)),('L = 19.60 m',dict(L=19.6)),('L = 19.95 m',dict(L=19.95)),('shape ENDF/B-VIII.0',dict(shape='ENDF/B-VIII.0')),('source +3 mm in x (proton beam)',dict(dsrc=(.3,0))),('source +10 mm in x',dict(dsrc=(1.,0)))]
    for n,kw in P:
        H=profile(**kw); x=np.arange(-44.5,45); mx=(H.sum(1)*x).sum()/H.sum(); mz=(H.sum(0)*x).sum()/H.sum(); XX,ZZ=np.meshgrid(x,x,indexing='ij'); q=np.hypot(XX-mx,ZZ-mz); o=np.argsort(q.ravel()); cu=np.cumsum(H.ravel()[o])/H.sum()
        r=dict(case=n,total=H.sum(),cx=mx,cz=mz,r50=q.ravel()[o][np.searchsorted(cu,.5)],r90=q.ravel()[o][np.searchsorted(cu,.9)],r99=q.ravel()[o][np.searchsorted(cu,.99)],frac_9_12=H[(q>9)&(q<12)].sum()/H.sum())
        for nm,off,ax,az in(('(6,0)',(6.,0.),-.0815,.0973),('(10,4.5)',(10.,4.5),-.019,.113),('(0,0) upright',(0.,0.),0,0)):
            v=carbon(H,off,ax,az); c0.setdefault(nm,v); r['12B '+nm]=v/c0[nm]
        rows.append(r); print({k:(round(float(v),3) if not isinstance(v,str) else v) for k,v in r.items()},flush=True)
    R=pd.DataFrame(rows); R['total']/=R.total[0]; R.to_csv('ring.csv',index=False)
    z=np.load('prof_ours_shielding.npz')
    for k in('direct','all'):
        H=z[k]; print('hall_g4',k,{nm:round(carbon(H,off,ax,az)/c0[nm],3) for nm,off,ax,az in(('(6,0)',(6.,0.),-.0815,.0973),('(10,4.5)',(10.,4.5),-.019,.113),('(0,0) upright',(0.,0.),0,0))})
