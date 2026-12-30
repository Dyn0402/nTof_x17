"""beam.py -- mean aluminium path of a beam neutron in the capsule (ray trace, straight up, profile of the gun), its change with position, lean, beam width and nose; and energy dependence of the captures against flux x 1/v -> beam.csv"""
import numpy as np,pandas as pd,uproot; R0='/home/dylan/.claude/jobs/22d6414e/tmp/captrk/src/data/ear2_profile_july2021_L19.3.root'
f=uproot.open(R0); b=f['bands'].arrays(library='pd') if 'bands' in f else None
H=[f[k] for k in f.keys() if 'TH2' in f.classname_of(k)]; h=H[0]; print(len(H)); rng=np.random.default_rng(1)
def rays(h,n):
    v,x,y=h.to_numpy(); p=v.ravel()/v.sum(); i=rng.choice(len(p),n,p=p); ix,iy=np.unravel_index(i,v.shape); return x[ix]+rng.random(n)*(x[1]-x[0]),y[iy]+rng.random(n)*(y[1]-y[0])
za=np.r_[-35,-34,-33,-31,-29,-27,-25,-23,-21,-20,-15,-5,5,15,20,21,23,25,27,29,31,33,35,37,39,40,45,50,51.]; ra=np.r_[0,3.803,5.287,7.206,8.48,9.375,9.994,10.386,10.6,10.6,10.6,10.6,10.6,10.6,10.6,10.6,10.386,9.994,9.375,8.48,7.206,5.747,4.708,4.015,3.621,3.5,3.5,3.5,3.5]*11.3/10.6
zg=np.r_[-29.5,-28,-26,-24,-22,-20,-15,-5,5,15,20,22,24,26,28,30,32,34,36,38,40,44,50.7]; rg=np.r_[.001,6,8,9.165,9.798,10,10,10,10,10,10,9.798,9.165,8,6.299,4.842,3.66,2.711,1.967,1.41,1.026,.75,.75]*1.08
def path(X,Z,q=(-15.2,-35,-8.1,-.020,.111),nose=0.,he=0.):      # nose: gas moved down by this many mm at the lower end; he: attenuation per mm of gas
    s=np.arange(-36,52,.25)+.125; a=np.array([q[3],1,q[4]]); a=a/np.linalg.norm(a); T=np.zeros(len(X)); att=np.ones(len(X)); low=np.zeros(len(X))
    for t in s:
        dx,dy,dz=X-q[0],t,Z-q[2]; w=dx*a[0]+dy*a[1]+dz*a[2]; r=np.sqrt(np.maximum(dx*dx+dy*dy+dz*dz-w*w,0)); A=(r<np.interp(w,za,ra,-1,-1)); wg=np.where(w<0,np.minimum(w+nose,0),w); G=(r<np.interp(wg,zg,rg,-1,-1)); al=A&~G; T+=al*att*.25; low+=(al&(w<-20))*att*.25; att=att*np.exp(-he*G*.25)
    return T.mean(),low.mean()
if __name__=='__main__':
    n=400000; u,v=rays(h,n); u=u*(10 if abs(h.axis(0).edges()).max()<30 else 1); v=v*(10 if abs(h.axis(1).edges()).max()<30 else 1); print('profile rms',u.std(),v.std(),'mean',u.mean(),v.mean(),'r50',np.median(np.hypot(u-u.mean(),v-v.mean()))); X0,Z0=u-u.mean()-4.3,v-v.mean()-1.1
    O=[]; P=(-15.2,-35,-8.1,-.020,.111); go=lambda nm,X=X0,Z=Z0,q=P,nose=0,he=0: O.append((nm,*path(X,Z,q,nose,he)))
    for E in (.0143,.032,.082,.224): go(f'nominal, 3He at {E*1e3:.0f} meV',he=0.0111*np.sqrt(.0253/E)*5333e-24*1e23 if 0 else 10*np.sqrt(.0253/E))   # 3He is black: 500 bar, ~1.2e22/cm3 x 5333 b = 6.4/mm at thermal
    for d in (-3,3): go(f'capsule x {d:+d} mm',q=(P[0]+d,*P[1:]),he=6); go(f'capsule z {d:+d} mm',q=(*P[:2],P[2]+d,*P[3:]),he=6)
    for d in (-.05,.05): go(f'lean z {d:+.2f}',q=(*P[:4],P[4]+d),he=6); go(f'lean x {d:+.2f}',q=(*P[:3],P[3]+d,P[4]),he=6)
    go('upright',q=(*P[:3],0,0),he=6); go('on the beam axis',q=(-4.3,-35,-1.1,0,0),he=6)
    for k in (.9,1.1): go(f'beam width x{k}',X=(X0+4.3)*k-4.3,Z=(Z0+1.1)*k-1.1,he=6)
    for d in (1,-1): go(f'nose {-d:+d} mm',nose=-d,he=6)
    go('ends as thick as the barrel (nose -4.9 mm)',nose=-4.9,he=6)
    O=pd.DataFrame(O,columns=['case','mm','nose_mm']); O['rel']=O.mm/O.mm[1]; O.to_csv('beam.csv',index=False); print(O.round(3).to_string())
    c=pd.read_parquet('../../holistic4/captrk/cappts.parquet'); e=np.r_[.0012,.0025,.005,.01,.016,.0236,.0315,.05]; import sys; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ear2_beam import flux; N,ed=flux.per_pulse(); m=np.sqrt(ed[1:]*ed[:-1]); cs=[]
    for a,z in zip(e[:-1],e[1:]): w=c.weight[(c.neutron_E_eV>a)&(c.neutron_E_eV<z)]; k=(m>a)&(m<z); s=np.interp(np.log([a,z]),np.log(m),np.cumsum(N/np.sqrt(m))); cs.append((a,z,19.65/np.sqrt(2*z*1.602177e-19/1.674927e-27)*1e3,19.65/np.sqrt(2*a*1.602177e-19/1.674927e-27)*1e3,w.sum()/(s[1]-s[0]),(w**2).sum()**.5/(s[1]-s[0])))
    cs=pd.DataFrame(cs,columns='elo ehi t_lo t_hi k ek'.split()); m0=cs.k.iloc[-2]; cs.k/=m0; cs.ek/=m0; cs.to_csv('cap_vs_1v.csv',index=False); print('captures / (flux x 1/v), relative'); print(cs.round(4).to_string())
    print('pose cases, offset capsule - beam at y = -35 (x, z)'); S=[]
    for nm,ox,oz in (('Geant4 (10.9, 7.0)',10.9,7.),('both (10, 4.5)',10,4.5),('tracks alone (6.8, 1.5)',6.8,1.5),('arm rates alone (13.5, 7.2)',13.5,7.2),('(8, 2)',8,2),('(12, 6)',12,6)): S.append((nm,*path(X0,Z0,(-4.3-ox,-35,-1.1-oz,-.02,.111),0,6)))
    S=pd.DataFrame(S,columns=['pose','mm','nose_mm']); S['rel']=S.mm/S.mm[0]; r=np.random.default_rng(5); T=[path(X0[:30000],Z0[:30000],(-4.3-10-r.normal(0,1.3),-35,-1.1-4.5-r.normal(0,1.6),-.02,.111),0,6)[0] for _ in range(60)]; print(S.round(3).to_string()); print('toys around (10,4.5): mean %.3f rms %.3f of nominal'%(np.mean(T)/S.mm[0],np.std(T)/S.mm[0])); S.to_csv('pose.csv',index=False)
