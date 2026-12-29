"""comp.py -- plastic spectra 1-7 MeV in time bins = h x (Geant4 pulses from hydrogen captures) + k x (all other Geant4 pulses): is the excess of the non-hydrogen part really gone after 12 ms, or do both parts fall together? 5 % per bin assumed for the shape. -> comp.csv"""
import sys,os; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic4/hard'); os.chdir('/media/ucla/work/ntof_pass2/holistic4/hard')
from lib import *; OUT='/media/ucla/work/ntof_pass2/holistic4/ref4b/'
T=np.array([1.0079,2.4,5,7,9,11,14,19.95]); E=np.r_[1,1.25,1.5,1.75,2,2.25,2.5,3,3.5,4,4.5,5,6,7]; O=[]; M={}
SETB=dict(all8=BARS,lin3=['A1','A2','B2'])
for s in('none','B4C','3He','E_none','E_3He','E_nopb'):
    x=loadmc(s); b=bars(x); q=b[:,3].astype(int); H=(x['kind'][q]==1)&(x['Z'][q]==1)
    for bn,bb in SETB.items():
        ii=[BARS.index(v) for v in bb]; k=np.isin(b[:,4],ii)
        for hn,m in(('H',H),('X',~H)): z=b[k&m]; M[s,bn,hn]=(np.histogram2d(z[:,1],z[:,0],(T,E),weights=z[:,2])[0],np.histogram2d(z[:,1],z[:,0],(T,E),weights=4*z[:,2]**2)[0])
for bn,bb in SETB.items():
    for p in('none','B4C','3He'):
        d,v=cube(p,T,E,bars_=bb); d,v=d.sum(0),v.sum(0)
        for en in('lead','nolead','none'):
            e={'lead':'E_3He' if p=='3He' else 'E_none','nolead':'E_nopb','none':None}[en]; h,vh=M[p,bn,'H']; x,vx=M[p,bn,'X']; 
            if e: h,vh,x,vx=h+M[e,bn,'H'][0],vh+M[e,bn,'H'][1],x+M[e,bn,'X'][0],vx+M[e,bn,'X'][1]
            for i in range(len(T)-1):
                c=np.ones(2)
                for _ in range(8): V=v[i]+c[0]**2*vh[i]+c[1]**2*vx[i]+(.05*d[i])**2; A=np.c_[h[i],x[i]]; C=np.linalg.inv((A.T/V)@A); c=C@(A.T/V)@d[i]
                r=c[1]/c[0]; O.append(dict(bars=bn,per=p,edge=en,lo=T[i],hi=T[i+1],h=c[0],eh=C[0,0]**.5,k=c[1],ek=C[1,1]**.5,r=r,er=r*np.sqrt(C[0,0]/c[0]**2+C[1,1]/c[1]**2-2*C[0,1]/c[0]/c[1]),chi=((d[i]-A@c)**2/V).sum(),ndf=len(d[i])-2))
O=pd.DataFrame(O); O.to_csv(OUT+'comp.csv',index=False)
for (b,p,e),q in O.groupby(['bars','per','edge'],sort=False):
    f=lambda v,s:(lambda m:(m,(((v-m)/s)**2).sum()))((v/s**2).sum()/(1/s**2).sum()); print(b,p,e,'\n   h',q.h.round(2).tolist(),'+-',q.eh.round(2).tolist(),'\n   k',q.k.round(2).tolist(),'+-',q.ek.round(2).tolist(),'flat %.2f chi2 %.1f/6'%f(q.k,q.ek),'\n   k/h',q.r.round(2).tolist(),'+-',q.er.round(2).tolist(),'flat %.2f chi2 %.1f/6'%f(q.r,q.er),' fit chi2/11',q.chi.round(0).tolist())
