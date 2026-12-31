"""recov.py -- recovery after the flash.  (1) share of working strips against time (blocked = no sample-to-sample noise), per pulse class; T = time at which half of the strips work (median strip).
(2) efficiency for own triggers against time.  -> recov.csv, receff.csv"""
from lib import *
import warnings; warnings.filterwarnings('ignore')
E=np.r_[np.arange(1,10,.5),np.arange(10,26,1.)]; EF=np.r_[1,2,3,4,5,6,7,8,9,10,12,14,17,20,25,76.]
W,Q=[],[]
for f in sorted(glob.glob('meas/*.pkl')):
    R=pd.read_pickle(f); F=R['F']; k=os.path.basename(f)[:-4]
    if F is None: continue
    t=F.t_dream_ns.to_numpy()/1e6; I=F.intensity_e10.to_numpy(); phys=(F.is_flash==0).to_numpy(); cl=np.where(I>600,'ded',np.where(I>150,'par',''))
    arm=sel(F,.5,76,0.,0.)
    for i,a in enumerate(ARMS):
        for v in 'xy':
            nb=R[a][v].nblk.to_numpy(); nl=512-R[a+v+'info']['dead']
            for c in ('ded','par'):
                m=phys&(cl==c); late=1-nb[m&(t>30)].mean()/nl
                w=np.array([1-nb[m&(t>=lo)&(t<hi)].mean()/nl if (m&(t>=lo)&(t<hi)).sum()>=5 else np.nan for lo,hi in zip(E[:-1],E[1:])])
                tc=(E[1:]+E[:-1])/2; ok=np.isfinite(w); T=np.nan
                if ok.sum()>5:
                    y=w[ok]; x=tc[ok]; below=np.where(y<.5)[0]
                    if len(below)==0: T=0.
                    elif below[-1]<len(y)-1: j=below[-1]; T=x[j]+(.5-y[j])/(y[j+1]-y[j])*(x[j+1]-x[j])
                    else: T=99.
                W.append(dict(acq=k,run=k.split('__')[0],ch=a,view=v,Vm=R['set'][a][0],Vd=R['set'][a][1],cls=c,T50=T,late=late,w5=np.interp(5,tc[ok],w[ok]) if ok.any() else np.nan))
        hx,hy=(R[a]['x'].n>=3).to_numpy(),(R[a]['y'].n>=3).to_numpy()
        for c in ('ded','par'):
            for lo,hi in zip(EF[:-1],EF[1:]):
                m=(cl==c)&(t>=lo)&(t<hi); on,off=m&(arm==i),m&(arm>=0)&(arm!=i); Q.append(dict(acq=k,run=k.split('__')[0],ch=a,Vm=R['set'][a][0],Vd=R['set'][a][1],cls=c,lo=lo,hi=hi,non=on.sum(),kx=(hx&on).sum(),ky=(hy&on).sum(),kxy=(hx&hy&on).sum(),noff=off.sum(),bx=(hx&off).sum(),by=(hy&off).sum(),bxy=(hx&hy&off).sum()))
pd.DataFrame(W).to_csv('recov.csv',index=False); pd.DataFrame(Q).to_csv('receff.csv',index=False)
