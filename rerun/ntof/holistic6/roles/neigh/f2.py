"""f2.py -- share f of the late tracked own triggers that comes from decays outside the capsule. Distance of the line from the capsule axis (dca) and height there; templates: capsule (B2_1), counters (plastic, wall, liquid, vessel, carbon weights, births as sampled), beam-off."""
import sys,os; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); os.chdir(P2)
import simlib as S,numpy as np,pandas as pd; os.chdir(HERE); X='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'; ID=dict(D=0,B=1,A=2,C=3)
def dca(P,D):
    n=np.cross(D,S.AX); n/=np.linalg.norm(n,axis=1)[:,None]; s=((P-S.CAP)*n).sum(1); w=P-S.CAP; a=S.AX; de=w@a; dd=(D*w).sum(1); b=D@a; t=(b*de-dd)/(1-b*b); return s,(P+t[:,None]*D)[:,1]
def simt(b,a,rep=4,seed=1):
    q=b[(b.arm==ID[a])&b.tr&b.trk]; q=q.iloc[np.tile(np.arange(len(q)),rep)]; P=q[['gx','gy','gz']].to_numpy(float).copy(); V=q[['px','py','pz']].to_numpy(float); i=2 if a in 'AC' else 0; o=2-i; T=np.stack([V[:,o]/V[:,i],V[:,1]/V[:,i]],1); rng=np.random.default_rng(seed); s=np.hypot(0,.075/(q.ke.to_numpy()+.4))[:,None]; T=T+S.err(T,a,rng,'cos',0.)+rng.normal(size=T.shape)*s; k=np.abs(T).max(1)<.5; D=np.zeros_like(P); D[:,i]=1; D[:,o]=T[:,0]; D[:,1]=T[:,1]; D*=np.sign(P[:,i])[:,None]; D/=np.linalg.norm(D,axis=1)[:,None]; return dca(P[k],D[k]),k.sum()/rep
caps,_=S.read([X+'B2_1']); out={c:S.read([X+c+'_1']) for c in ('plastic','wall','liquid','lsvessel')}; d=pd.read_parquet('single_tracks.parquet'); E=np.r_[-np.inf,np.arange(-200,201,8.),np.inf]; R=[]
FL=dict(plastic=85985,wall=38871,liquid=139281,lsvessel=53675); CW=dict(plastic=1.,wall=.25/.452,liquid=2.164/1.62,lsvessel=.827/.624)
from scipy.optimize import nnls
for a in 'ABCD':
    m=d[(d.arm==a)&~d.off&(d.ms>=26)]; s,y=dca(m[['p0_x','p0_y','p0_z']].to_numpy(float),m[['d_x','d_y','d_z']].to_numpy(float)); (c,cy),nc=simt(caps,a); O=np.zeros(len(E)-1); no=0; Oin=0
    for k,(b,n) in out.items():
        (o,oy),z=simt(b,a); O+=np.histogram(o,E)[0]*CW[k]*FL[k]/n; print('   ',a,k,'tracked triggers per 1e5 births %.1f'%(z/n*1e5),'|dca|<40: %.2f'%(abs(o)<40).mean())
    m0=d[(d.arm==a)&d.off]; CO=np.histogram(dca(m0[['p0_x','p0_y','p0_z']].to_numpy(float),m0[['d_x','d_y','d_z']].to_numpy(float))[0],E)[0]*1. if len(m0) else None
    h=np.histogram(s,E)[0]*1.; H=np.histogram(c,E)[0]*1.; H/=H.sum(); O/=O.sum(); T=[H,O]; cz=0
    w=1/np.sqrt(np.maximum(h,1)+(.03*h)**2); x,r=nnls(np.stack([H,O],1)*w[:,None],h*w); tail=lambda v,L:(np.abs(v)>L).mean()
    R.append(dict(arm=a,n=len(s),caps=x[0]/x.sum(),out=x[1]/x.sum(),chi2=r**2,ndf=len(h)-2,**{f'data>{L}':tail(s,L) for L in (30,60,100)},**{f'caps>{L}':tail(c,L) for L in (30,60,100)},med=np.median(s),s68d=np.percentile(abs(s-np.median(s)),50),s68s=np.percentile(abs(c-np.median(c)),50)))
    if CO is not None: CO/=CO.sum(); x,r=nnls(np.stack([H,O,CO],1)*w[:,None],h*w); R[-1].update(caps3=x[0]/x.sum(),out3=x[1]/x.sum(),cos3=x[2]/x.sum(),chi23=r**2)
pd.set_option('display.width',250); print(pd.DataFrame(R).round(3).T.to_string())
