"""const.py -- how large is the time-constant part (cosmic muons, 28Al, room) inside the late spectrum of 224570, and what does the old subtraction (late spectrum scaled as pure 12B) do at 11-20 ms? -> const.npz"""
import os,sys; R4='/media/ucla/work/ntof_pass2/holistic4/'; os.chdir(R4+'response'); src=open('early2.py').read(); src=src[:src.index('MS={n:')].replace("H=os.getcwd()+'/'",f"H='{R4}response/'"); exec(src); os.chdir('/media/ucla/work/ntof_pass2/holistic5/slow')
EB=np.arange(1,10.01,.25); nE=len(EB)-1; m=mnew(); ZP=np.load(H3+'ref3/room2/r_224570.npz'); TE,AE=ZP['TE'],ZP['AE']
def spec(z,b,per,TT):
    C=np.vstack([np.zeros(400),np.cumsum(z['H_'+b],0)]); h=np.diff(np.array([np.interp(np.log(TT),np.log(TE),C[:,k]) for k in range(400)]).T,axis=0); e=m(EB,b,per); return np.array([np.diff(np.interp(e,AE,np.r_[0,np.cumsum(k)])) for k in h])/float(z['Q_'+b[0]])
TL=np.array([32,36,40,45,50,55,60,66,72,79.]); L=np.array([spec(ZP,b,'prod',TL) for b in BARS]); w=np.array([ex(a,c) for a,c in zip(TL[:-1],TL[1:])]); dt=np.diff(TL)
A=np.c_[w,dt]; B=np.zeros((8,nE)); K=np.zeros((8,nE)); EK=K.copy()
for i in range(8):
    q=float(ZP['Q_'+BARS[i][0]])
    for k in range(nE):
        y=L[i][:,k]; s=np.sqrt(np.maximum(y*q,4))/q; a=A/s[:,None]; cv=np.linalg.inv(a.T@a); p=cv@a.T@(y/s); B[i,k],K[i,k]=p; EK[i,k]=cv[1,1]**.5
if __name__=='__main__':
    for nm,(u,v) in dict(soft=(0,3),step=(3,6),e25_3=(6,8),hard=(8,24),h79=(24,32),h9=(32,36)).items(): print(nm,'12B amplitude %.0f'%B[:,u:v].sum(),'constant per ms %.2f +- %.2f'%(K[:,u:v].sum(),(EK[:,u:v]**2).sum()**.5),'share of the constant at 32-79: %.2f'%(K[:,u:v].sum()*47/L[:,:,u:v].sum()),'per bar',K[:,u:v].sum(1).round(3))
    for per in('none','B4C','3He'):
        for t0,t1 in((7,9),(9,11),(11,14),(14,19.95)):
            Q=0;D=np.zeros((8,nE))
            for r in RUN[per]:
                z=np.load(H3+f'ref3/room2/r_{r}.npz')
                for i,b in enumerate(BARS): D[i]+=spec(z,b,per,np.array([t0,t1]))[0]*float(z['Q_'+b[0]])
            Qs=np.array([sum(float(np.load(H3+f'ref3/room2/r_{r}.npz')['Q_'+b[0]]) for r in RUN[per]) for b in BARS]); D/=Qs[:,None]
            old=F[per]*ex(t0,t1)*L.sum(1)/ex(32,79); new=F[per]*ex(t0,t1)*B; c=K*(t1-t0)
            print(per,t0,t1,' | '.join(f'{n}: data {D[:,u:v].sum():.0f} old sub {old[:,u:v].sum():.0f} new 12B {new[:,u:v].sum():.0f} + const {c[:,u:v].sum():.0f}' for n,(u,v) in dict(soft=(0,3),step=(3,6),hard=(8,24)).items()))
