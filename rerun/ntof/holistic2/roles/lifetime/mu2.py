"""mu2.py -- stopped cosmic muons, beam-off runs >= 224608: start = plastic pulse, stop = later pulse in EITHER plastic bar or the liquid of the same arm (each stop used once, with the nearest start) -> mu2.npz, mu2.csv"""
import numpy as np,glob,pandas as pd,os; from mu_fit import fit
if not os.path.exists('mu2.npz'):
    O=[];W=0
    for f in sorted(glob.glob('red/lt_*.npz')):
        r=int(f[-10:-4])
        if r<224608 or r in(224622,224627,224651,224658,224706): continue
        z=np.load(f)
        if len(z['ZB'])<len(z['bn']): continue
        Z=z['ZP']; W+=len(z['bn'])
        for a in range(4):
            q=((Z['det']==4+a)|(Z['det']==8+a))&(Z['a']>=40); k=Z['b'][q]*1e9+Z['t'][q]; A=Z['a'][q]; c=np.where(Z['det'][q]==4+a,Z['ch'][q],3); o=np.argsort(k); k,A,c=k[o],A[o],c[o]
            for n in range(1,7):
                g=k[n:]-k[:-n]; ok=(g>150)&(g<50000)&(c[:-n]<3); O.append(np.stack([np.full(ok.sum(),a),c[:-n][ok],c[n:][ok],g[ok],A[:-n][ok],A[n:][ok]],1))
    np.savez('mu2.npz',P=np.concatenate(O).astype('f4'),W=W)
z=np.load('mu2.npz'); P=z['P']; same=P[:,1]==P[:,2]; oth=(P[:,2]<3)&~same; liq=P[:,2]==3; rows=[]
for lab,s in(('same bar',same),('other bar',oth),('liquid',liq),('all',same|oth|liq)):
    for a1,a2 in((60,100),(60,150),(100,150),(150,150)):
        for lo in(600,1000,1500): r=fit(P[s&(P[:,4]>=a1)&(P[:,5]>=a2),3],lo,45000); rows.append(dict(stop=lab,a1=a1,a2=a2,lo=lo,tau=r[0],err=r[1],decays=r[2],n=r[3],flat=r[4]))
R=pd.DataFrame(rows); R.to_csv('mu2.csv',index=False); print(R.round(3).to_string())
