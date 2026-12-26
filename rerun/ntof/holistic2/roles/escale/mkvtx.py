"""mkvtx.py -> vtx.csv: source points for the light simulation. SrcLb/SrcRb/SrcLf: 3 mm behind (in front of) the centre of bar L (R) of Geant4 arm 2 (= data arm A); In_plas / In_liq: uniform in all bars / behind them; plus early's sheets."""
import numpy as np
rng=np.random.default_rng(5); D={0:204.,1:204.,2:204.5,3:204.5}; pin=[15.5,15.75,16.35,17.3]; gap=[65,61,63,61]; out=[]
UH=np.array([[0,0,-1],[0,0,1],[1,0,0],[-1,0,0.]]); WH=np.array([[1,0,0],[-1,0,0],[0,0,1],[0,0,-1.]])
world=lambda a,u,v,w:WH[a]*(D[a]+w)+UH[a]*(u-pin[a])+np.array([0,v,0])
wc=lambda a:145.+gap[a]+10.22
for i in range(3000):
    r=2*np.sqrt(rng.uniform()); p=rng.uniform(0,2*np.pi); x,y=r*np.cos(p),r*np.sin(p)
    out+=[('SrcLb',*world(2,-101.6+x,y,wc(2)+13.5)),('SrcRb',*world(2,101.6+x,y,wc(2)+13.5)),('SrcLf',*world(2,-101.6+x,y,wc(2)-13.5))]
for i in range(60000):
    a=i%4; s=rng.choice([-1,1]); out.append(('In_plas',*world(a,s*101.6+rng.uniform(-100,100),rng.uniform(-150,150),wc(a)+rng.uniform(-10,10))))
    if i<30000: out.append(('In_liq',*world(a,rng.uniform(-200,200),rng.uniform(-200,200),wc(a)+rng.uniform(40,90))))
t=open('../../holistic/early/vtx3.csv').read().rstrip(); open('vtx.csv','w').write(t+'\n'+'\n'.join(f'{o[0]},{o[1]:.3f},{o[2]:.3f},{o[3]:.3f}' for o in out)+'\n')
