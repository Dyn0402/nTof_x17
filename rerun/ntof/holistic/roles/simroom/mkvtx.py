"""mkvtx.py -- source vertices (world mm) for triggers per capture: test sheets at the SiPM walls, wrapping of the plastic bars, and points in the existing aluminium (mechanics table) -> vtx.csv"""
import numpy as np,csv
rng=np.random.default_rng(1); D={0:204.,1:204.,2:204.5,3:204.5}; pin=[15.5,15.75,16.35,17.3]; gap=[65,61,63,61]; out=[]
UH=np.array([[0,0,-1],[0,0,1],[1,0,0],[-1,0,0.]]); WH=np.array([[1,0,0],[-1,0,0],[0,0,1],[0,0,-1.]])
def world(a,u,v,w,p): return WH[a]*(D[a]+w)+UH[a]*(u-(pin[a] if p else 0))+np.array([0,v,0])
for nm,w in (('front',114.),('back',137.)):
    for i in range(40000): a=i%4; out.append((f'Src_{nm}',*world(a,rng.uniform(-250,250),rng.uniform(-240,240),w+rng.uniform(-.05,.05),0)))
for i in range(40000):        # wrapping: centre plane of the tape, faces by area (200.2+.2, 300.2+.2, 20.04+.2)
    a=i%4; s=rng.choice([-1,1]); hu,hv,hw=100.12,150.12,10.12; f=rng.choice(6,p=np.array([2*hu*2*hv]*2+[2*hu*2*hw]*2+[2*hv*2*hw]*2)/(8*(hu*hv+hu*hw+hv*hw)))
    x=np.array([rng.uniform(-hu,hu),rng.uniform(-hv,hv),rng.uniform(-hw,hw)]); ax={0:2,1:2,2:1,3:1,4:0,5:0}[f]; x[ax]=[hu,hv,hw][ax]*(1 if f%2 else -1); wc=145.+gap[a]+hw+.1
    out.append(('Src_wrap',*world(a,s*(hu+.1+1.5)+x[0],x[1],wc+x[2],1)))
for i in range(40000): a=i%4; out.append(('Src_board',*world(a,rng.uniform(-169,169),rng.uniform(-169,169),47.+rng.uniform(-.05,.05),1)))
M=list(csv.DictReader(l for l in open('g4/MX17_Full_Geant/data/geometry/ntof_mechanics_g4.csv') if not l.startswith('#')))
for k in('plate_out','plate_in','wallbar','bracket'):
    m=[x for x in M if x['kind']==k]; V=np.array([float(x['hx'])*float(x['hy'])*float(x['hz']) for x in m]); 
    for i in rng.choice(len(m),20000,p=V/V.sum()): x=m[i]; out.append((f'Src_{k}',*[float(x['c'+c])+rng.uniform(-.98,.98)*float(x['h'+c]) for c in'xyz']))
csv.writer(open(__import__('sys').argv[1],'w')).writerows([('volume','x_mm','y_mm','z_mm')]+[(o[0],*[f'{v:.3f}' for v in o[1:]]) for o in out]); print(len(out))
