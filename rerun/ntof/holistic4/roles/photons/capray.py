"""capray.py -- 27Al captures in the capsule from a ray trace that uses no Geant4: beam.py profile, flux.py, drawn or published liner at captrk's pose, straight neutrons (absorption; optionally removal by scattering), sigma 0.231 b 1/v. Compared with captrk's Geant4 captures. -> capray.csv"""
import numpy as np,pandas as pd,re; from ear2_beam import beam,flux
src=open('/home/dylan/CLionProjects/MX17_Full_Geant_room/src/DetectorConstruction.cc').read(); arr=lambda nm:np.array([float(x) for x in re.findall(r'(-?[\d.]+)\*mm',re.search(nm+r'\[n(?:Gas|Al)\] = \{(.*?)\};',src,re.S).group(1))])
zg,rg,zv,ra=[arr(k) for k in('zGas','roGas','zVessel','roAl')]
n,e=flux.per_pulse(); c=np.sqrt(e[1:]*e[:-1]); tms=lambda E:19.65/np.sqrt(2*E*1.602177e-19/1.674927e-27)*1e3
NR=40000; rng=np.random.default_rng(5)
def trace(E,pub=True,wrap=1.2,off=(10.9,7.),lean=(-.02,.111),scat=False,L=19.65,nose=0.,nr=NR,sAl=.231):
    """mean captures per neutron in Al, by height part; capsule frame: s along the axis (beam goes to +s)"""
    x,z,_,_=beam.sample(nr,np.random.default_rng(5),L=L); x=x+off[0]; z=z+off[1]                 # position relative to the capsule axis at its centre
    N=np.sqrt(1+lean[0]**2+lean[1]**2); g,a=(1.08,11.3/10.6) if pub else (1.,1.); sv=np.sqrt(.0253/E); d=.25
    nHe=62.7e-3/3.016*.6022*5333*sv; nAl=2.699/26.98*.6022*sAl*sv; sH=np.interp(np.log(E),np.log([.001,.01,.0253,.05,.1,.4,1.]),[115,70,55,45,34,23,21]) ; wS=1.55*.6022*(.0207/1.008*sH+.8968/12.011*4.75+.0826/16*3.9); aS=.0602*1.45
    T=np.ones(nr); tot=np.zeros(3)
    for y in np.arange(-40-nose,56,d)+d/2:
        s=(lean[0]*x+y+lean[1]*z)/N; r=np.sqrt(np.maximum(x*x+y*y+z*z-s*s,0)); R=np.interp(s,zv,ra*a,left=-1,right=-1); G=np.interp(s,zg,rg*g,left=-1,right=-1); G=np.where((s<-29.5)|(s>50.7),-1,G)
        if nose: R=np.where((s<-20)&(s>-35-nose),np.maximum(R,np.interp(s+0*nose,zv-nose*(zv<-20),ra*a,left=-1)),R)
        he=r<G; al=(r<R)&~he; w=(r<np.where(R>0,R+wrap,-1))&~al&~he
        ab=T*al*(1-np.exp(-nAl*d/10)); p=(s>-20).astype(int)+(s>20); tot+=np.bincount(p,ab,3)
        T=T*np.exp(-d/10*(he*nHe+al*(nAl+(aS if scat else 0))+w*(wS if scat else 0)))
    return tot/nr
if __name__=='__main__':
    q=pd.read_parquet('../captrk/cappts.parquet'); NP=n[(c>=.001)&(c<=.05)].sum(); qt=tms(q.neutron_E_eV); R=[]
    for lo,hi in((5,8),(8,10),(10,12),(12,16),(16,25)):
        m=(tms(c)>lo)&(tms(c)<hi); E0=np.exp(np.average(np.log(c[m]),weights=n[m])); o=dict(lo=lo,hi=hi,E_meV=E0*1e3,neutrons=n[m].sum()); k=qt.between(lo,hi); o['g4']=q.weight[k].sum()*NP/3.2e6 if lo>=8 else np.nan
        for nm,kw in dict(ray=dict(),ray_scat=dict(scat=True),drawn=dict(pub=False,wrap=.9),L195=dict(L=19.5),centred=dict(off=(0,0)),off_p2=dict(off=(12.9,8.3)),off_m2=dict(off=(8.9,5.7)),upright=dict(lean=(0,0))).items():
            t=trace(E0,**kw); o[nm]=t.sum()*n[m].sum()
            if nm=='ray': o['nose%']=100*t[0]/t.sum()
        R.append(o)
    R=pd.DataFrame(R); R['g4_ray']=R.g4/R.ray; R['g4_scat']=R.g4/R.ray_scat; R.to_csv('capray.csv',index=False); pd.set_option('display.width',250); print(R.round(3).to_string())
