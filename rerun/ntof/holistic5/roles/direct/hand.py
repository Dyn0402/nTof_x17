"""hand.py -- by hand: B4C disc share, holder plate share, scattering against the disc offset; what offset the 478 keV rate asks for; capsule fibre 12 / 16.4 g, tape, air, windows. Uses moder/hand4.py. -> hand.csv"""
import io,contextlib,os,sys
os.chdir('/media/ucla/work/ntof_pass2/holistic4/moder'); exec(open('hand4.py').read()); os.chdir('/media/ucla/work/ntof_pass2/holistic5/direct')
import pandas as pd
bw=np.hypot(bx,bz); print('real beam used: r50 %.1f r90 %.1f r99 %.1f mm'%tuple(np.quantile(bw,[.5,.9,.99])))
sB,sC=4.7,5.1; S=nb*(4*sB+sC); A=nb*4*.199*3840*sv; pd_=S/(S+A)*(1-np.exp(-(S+A)*.25)); ab=A/(S+A)*(1-np.exp(-(S+A)*.25)); PLs=1-np.exp(-.147*nA*(fH/1.008*40+fC/12.01*sC+fO/16*4.)); R=[]
Pc=P_.copy()
def at(dx,dz):   # disc and plate moved together, plate polygon given in the holder frame of the model at (-23,1.3)
    X_,Z_=bx-dx,bz-dz; f=(np.hypot(X_+23,Z_-1.3)<30.25); g=(Path(Pc).contains_points(np.c_[X_,-Z_])|Path(Pc).contains_points(np.c_[X_,-Z_]))&(np.hypot(X_+23,Z_-1.3)>32.5); return f.mean(),g.mean()
f0,g0=at(0,0); print('model: disc share %.3f plate share %.3f'%(f0,g0))
for d in(8,4,0,-2,-4,-6,-8,-10,-12):
    f,g=at(d,0); R.append(dict(move=d,offset=np.hypot(-23+d+2.2,1.3+1.2),disc=f,plate=g,rel478=f/f0,sc_disc=f*(pd_*wE).sum(),sc_plate=g*PLs,transmitted=1-f*(ab*wE).sum()))
R=pd.DataFrame(R); R.to_csv('hand.csv',index=False); print(R.round(3).to_string()); print('plate scatter prob',PLs)
def fibre(mm):
    global rw; rw=np.where(rc>0,ra+mm,0); a,b=cap(0),cap(1); return a['CFRP'],b['CFRP']
for mm in(1.5,2.0): print('fibre wrap',mm,'mm: scattered free/bound',fibre(mm))
import csv
print('--- 3He capsule: fibre scattering against offset and wrap (mean of free and bound)')
x0,z0=x.copy(),z.copy()
def sc(dx,mm):
    global x,rw; x=x0-dx; rw=np.where(rc>0,ra+mm,0); a,b=cap(0),cap(1); x=x0.copy(); return (a['CFRP']+b['CFRP'])/2,(a['Al']+b['Al'])/2,(a['absHe']+b['absHe'])/2
for dx in(-3,0,3):
    for mm in(2.0,): print('capsule moved %+d mm (offset %.1f), wrap %.1f mm: fibre %.3f Al %.4f 3He absorbed %.3f'%((dx,np.hypot(-12.2+2.2+dx,-5.7+1.2),mm)+sc(dx,mm)))
def mass(mm): 
    y=np.arange(-36,51,.1); a=np.interp(y,zv,ra); b=np.interp(y,zv,np.where(rc>0,ra+mm,0)); return (np.pi*(b**2-a**2)*.1).sum()*1e-3*rho
for mm in(1.5,2.,2.3,2.6): print('wrap %.1f mm, mass %.1f g, fibre %.3f'%(mm,mass(mm),sc(0,mm)[0]))
