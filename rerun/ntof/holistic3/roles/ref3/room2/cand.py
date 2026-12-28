"""cand.py -- the residual (data - Geant4 - edge source) of each target against clean one-element templates (xs: deposit spectrum per capture behind 2 mm Al, right photons), H free; needed captures and mass at the thermal flux of the set-up. fig_place.png"""
from place2 import *; from scipy.optimize import nnls; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=pd.read_csv('../../xs/cap/reweight_capture.csv'); EL=R.groupby('Z').el.first().to_dict(); rng=np.random.default_rng(2)
def tz(z):
    q=R[(R.Z==z)&(R.Edep_lo>=.5)]; out=0
    for r in q.itertuples():
        e=rng.uniform(r.Edep_lo,r.Edep_hi,3000)
        for b in BARS: out=out+np.histogram(smear(e,rng.normal(size=3000),P.a[b],P.b[b]),ED)[0]*r.right_per_capture/3000/8
    return out
TZ={z:tz(z) for z in EL}; RES={}; MM={}
for p in per3:
    d,v=data(p); a,va=temp(p,lambda x:x['e']>0); b,vb=temp('E_'+p,lambda x:x['e']>0); h,vh=temp(p,isH); d,v,a,b,va,vb,h=[x.sum((0,1)) for x in(d,v,a,b,va,vb,h)]; RES[p]=(d-a-b,v+va+vb+(.03*d)**2,h,d); MM[p]=(a,b)
A_={1:1.,6:12,7:14,13:27,14:28.1,17:35.45,20:40.1,24:52,25:54.9,26:55.8,28:58.7,29:63.5}; SG={7:.075,13:.231,14:.171,17:33.5,20:.43,24:3.05,25:13.3,26:2.56,28:4.49,29:3.78}
AlC=5879+13789; print('chi2 / 17 of residual = k x element + h x H;  hard counts per capture (relative to Al); mass factor of Al-equivalent')
for z in (13,14,17,20,24,25,26,28,29,7):
    o=[]
    for p in per3:
        y,v,h,_=RES[p]; A=np.array([TZ[z],h,-h])/np.sqrt(v); f,r=nnls(A.T,y/np.sqrt(v)); o.append((round(r*r),round(f[1]-f[2],2)))
    print(EL[z].ljust(3),'chi2, H shift',dict(zip(per3,o)),'hard/capture rel. Al %.2f'%(TZ[z][HA].sum()/TZ[13][HA].sum()),'captures per kg rel. Al %.1f'%((SG[z]/A_[z])/(SG[13]/A_[13])))
c=lambda p:RES[p][0][HA].sum(); print('hard residual 3-7 MeV',{p:round(c(p)) for p in per3})
fig,ax=plt.subplots(1,3,figsize=(15,4.6)); em=.5*(ED[1:]+ED[:-1]); wd=np.diff(ED); col=dict(none='#2a6f97',B4C='#c4692b',**{'3He':'#4c8c4a'}); nm=dict(none='no target',B4C='B$_4$C',**{'3He':'$^3$He'})
for p in per3: y,v,h,d=RES[p]; m=MM[p][0]+MM[p][1]; ax[0].errorbar(em,d/m,np.sqrt(v)/m,fmt='o-',ms=4,c=col[p],label=nm[p])
ax[0].axhline(1,c='gray',lw=.8); ax[0].set(xlabel='energy in one plastic bar [MeV]',ylabel='data / (Geant4 + beam-edge source)',ylim=(0,4)); ax[0].legend(frameon=False)
lab=['nothing']+REG+['set-up','all, not H']; key=['nothing']+REG+['set-up (chamber..frame)','all not H']; C1=[];FF=[]
for n in key: g_=dict(CO)[n]; r=run('b',g_,n,.10,1.,quiet=True,zero=n=='nothing'); C1.append(r[0]); FF.append(1+r[1][0])
ax[1].barh(range(len(lab)),C1,color='#8fb0c4'); ax[1].set_yticks(range(len(lab)),lab); ax[1].invert_yaxis(); ax[1].axvline(71,c='k',ls='--',lw=.8); [ax[1].text(3,i,'x%.1f'%f,va='center') for i,f in enumerate(FF)]; ax[1].set(xlabel='$\\chi^2$ of one common factor (71 degrees, dashed)',title='region whose captures (not H) are scaled')
tm=np.sqrt(TW[1:]*TW[:-1])
for p in per3:
    q=lambda A:A.sum(0)[:,2:].sum(1); s=lambda A:A.sum(0)[:,0]; m=sum(T[p,r,k,0]+T[p,r,k,1] for r,k in AL); vm=sum(V[p,r,k,0]+V[p,r,k,1] for r,k in AL)
    ax[2].errorbar(tm,q(D[p])/q(m),q(D[p])/q(m)*np.sqrt(q(vm))/q(m),fmt='o-',c=col[p],label=nm[p]+' 3-8 MeV'); ax[2].errorbar(tm*1.03,s(D[p])/s(m),s(D[p])/s(m)*np.sqrt(s(vm))/s(m),fmt='s--',mfc='w',c=col[p],label=nm[p]+' 1-1.75 MeV')
ax[2].axhline(1,c='gray',lw=.8); ax[2].set(xscale='log',xlabel='time after the pulse [ms]',ylabel='data / (Geant4 + beam-edge source)',ylim=(0,3.2)); ax[2].legend(frameon=False,fontsize=8,ncol=2); [a.grid(alpha=.25) for a in ax]; plt.tight_layout(); plt.savefig('../fig_place.png',dpi=130); print(dict(zip(key,zip(np.round(C1),np.round(FF,1)))))
for p in per3: q=lambda A:A.sum(0)[:,2:].sum(1); m=sum(T[p,r,k,0]+T[p,r,k,1] for r,k in AL); print(p,'hard ratio with edge per time',q(D[p])/q(m),'total soft/hard',D[p][...,0].sum()/m[...,0].sum(),D[p][...,2:].sum()/m[...,2:].sum())
