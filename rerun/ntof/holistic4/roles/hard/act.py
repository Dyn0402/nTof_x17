"""act.py -- 38Cl in the two beam pauses. Bands of the plastics above 2.5 MeV and walls 1.5-3; build-up index of 38Cl from the pulse list (recorded pulses); fits with 28Al, 27Mg, 56Mn + 38Cl, or 24Na -> act.csv"""
import os,sys; H=os.getcwd(); os.chdir('/media/ucla/work/ntof_pass2/holistic2/ref_life'); sys.path.insert(0,'.')
from pause import *; import glob
EB=np.array([2,2.5,3,3.5,4.5,6]); t=[];q=[]
for f in glob.glob('../lifetime/sing/pulses_*.npz'): z=np.load(f); k=z['t']>1e6; t.append(z['t'][k]); q.append(z['q'][k])
t=np.concatenate(t);q=np.concatenate(q); IDX={}
for n in SET:
    last=np.load(f'../lifetime/sing/pulses_{SET[n][1]}.npz')['t'].max(); k=t<=last+1; tr=t[k]; print(n,'nominal pulses in the last 1, 3, 12 h',[round(q[k&(t>last-h*3600)].sum()) for h in(1,3,12)])
    for X,T in(('38Cl',37.23),('24Na',897.),('56Mn',154.7)): ta=T*60/np.log(2); IDX[n,X]=(q[k]*np.exp(-(last+3600-tr)/ta)).sum()/ta
print('decays/s at 60 min per atom made per pulse',{k:round(v,3) for k,v in IDX.items()})
d=np.loadtxt(H+'/sim/Cl38_tape_singles.csv',delimiter=',',usecols=(1,3,4,5),converters=None,dtype=float) if 0 else None
import pandas as pd; rng=np.random.default_rng(1); d=pd.read_csv(H+'/sim/Cl38_tape_singles.csv',names='e a k c E'.split()); NT=200000
p=d[d.k=='p'];w=d[d.k=='w']; Ep=p.E*(1+.06*rng.normal(size=len(p))/np.sqrt(p.E)); Ew=w.E*(1+.08*rng.normal(size=len(w))/np.sqrt(w.E))
rp=lambda a,b:((Ep>=a)&(Ep<b)).sum()/NT; rw=lambda a,b:((Ew>=a)&(Ew<b)).sum()/NT; print('counts per decay plastics',{b:round(rp(*b),4) for b in((.6,1),(1,1.6),(1.6,2.5),(2.5,3.5),(3,4.5),(3.5,4.5),(2.5,4.5))},'walls',{b:round(rw(*b),4) for b in((.11,.7),(1,1.5),(1.5,3))})
def lin(a,r,e,hs): A=np.c_[np.ones(len(a)),*[2**(-(a-60)/h) for h in hs]]/e[:,None]; C=np.linalg.inv(A.T@A); x=C@A.T@(r/e); return x,np.sqrt(np.diag(C)),((r/e-A@x)**2).sum()
R=[]
for lab,k,s,pr in(('p 1.6-2.5',1,slice(4,6),rp(1.6,2.5)),('p 2.5-3.5',1,slice(6,8),rp(2.5,3.5)),('p 3-4.5',1,slice(7,9),rp(3,4.5)),('p 3.5-4.5',1,slice(8,9),rp(3.5,4.5)),('p 2.5-4.5',1,slice(6,9),rp(2.5,4.5)),('p 4.5-8',1,slice(9,11),rp(4.5,8)),('w 1.5-3',0,slice(8,9),rw(1.5,3))):
    for n in SET:
        T_,SP,SW=load(n); a,r,e=bins(T_,(SW,SP)[k][:,:,s].sum((1,2)).astype(float),15.); pre=[2.245,9.44] if n=='6 Aug' else []
        o=dict(band=lab,pause=n,first=r[0],last=r[-8:].mean(),per1e4=IDX[n,'38Cl']*1e4*.0032*pr)
        for nm,h in(('const',[]),('38Cl',[37.23]),('56Mn',[154.7]),('24Na',[897.])): x,s_,c=lin(a,r,e,pre+h); o['chi_'+nm]=c; o['A_'+nm]=x[-1]; o['e_'+nm]=s_[-1]
        x,s_,c=lin(a,r,e,pre+[154.7,37.23]); o.update(A_ClMn=x[-1],e_ClMn=s_[-1],nb=len(a)); R.append(o)
R=pd.DataFrame(R); pd.set_option('display.width',250); print(R.round(2).to_string()); R.to_csv(H+'/act.csv',index=False)
