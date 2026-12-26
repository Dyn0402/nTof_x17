"""slowfit.py -- shape and size of the 114 min activity against 41Ar and 56Mn (slowpred.csv); capsule with and without Mn; both pauses or 29 July alone -> slowfit.csv, slowspec.csv"""
import numpy as np,pandas as pd; from pause2 import B
b=[x[0] for x in B]; R=pd.read_csv('slowpred.csv'); fac=np.r_[np.full(5,.75),np.full(4,.97)]; D=pd.read_csv('../../ref_life/pause3.csv'); D=D[D.X=='56Mn'].set_index('band').loc[b]
w,v=1/D.e1**2,1/D.e2**2; S={'both pauses':((D.slow_Aug*w+D.slow_Jul*v)/(w+v),(w+v)**-.5,1.),'29 July':(D.slow_Jul,D.e2,.2010/.1705)}
s=lambda m:(R[m][b].sum().to_numpy()*fac); ar=R.nuclide=='41Ar'; mn=~ar; cap=R.part=='cap'; M={'41Ar gas+gap+air':s(ar),'56Mn, all Al parts 1 %':s(mn),'56Mn, all but the capsule':s(mn&~cap),'56Mn, parts away from the walls (posts, frames, wall bars, flanges)':s(mn&R.part.isin(['post','frame','wbar','flange']))}; out=[]
for n,(m,e,k) in S.items():
    m,e=m.to_numpy(),e.to_numpy()
    for l,p in M.items():
        for sy in(.12,.25):
            p_=p*k; a=(m*p_/(e**2+(sy*m)**2)).sum()/(p_**2/(e**2+(sy*m)**2)).sum()
            for _ in range(20): er2=e**2+(sy*a*p_)**2; a=(m*p_/er2).sum()/(p_**2/er2).sum()
            c=((m-a*p_)**2/er2); out.append(dict(data=n,source=l,band_err=sy,scale=a,err=(p_**2/er2).sum()**-.5,chi2=c.sum(),worst=b[c.argmax()],pred_walls=p_[:5].sum(),data_walls=m[:5].sum(),pred_pl=p_[5:].sum(),data_pl=m[5:].sum()))
O=pd.DataFrame(out); O.to_csv('slowfit.csv',index=False); print(O.round(2).to_string())
m,e,k=S['both pauses']; q=lambda l:O[(O.data=='both pauses')&(O.source==l)&(O.band_err==.25)].scale.iloc[0]
A=M['41Ar gas+gap+air']; N=M['56Mn, all Al parts 1 %']; pd.DataFrame(dict(band=b,data=m.to_numpy(),err=e.to_numpy(),Ar_pred=A,Ar_scaled=A*q('41Ar gas+gap+air'),Mn_pred1pct=N,Mn_scaled=N*q('56Mn, all Al parts 1 %'))).to_csv('slowspec.csv',index=False)
eps=R[mn].eval('walls_per_decay*atoms').sum()/R[mn].atoms.sum(); print('mean walls per 56Mn decay',eps,'; atoms per pulse needed for 50 Hz in the walls at 0.05 per decay and index 0.17-0.20:',50.6/.05/.1705,50.6/.112/.201)
