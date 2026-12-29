"""t1: hard and soft, data / G4 by fine time; G4 by decade; photon sources rg, bg."""
from lib import *
np.set_printoptions(linewidth=220,precision=1,suppress=True)
T=np.array([.3,.45,.7,1.01,1.3,1.7,2.2,2.8,3.6,4.6,6,8,11,15,19.95]); E=[1,1.75,3,7]; X={}
print('T',T)
for s in SETS: x=loadmc(s); X[s]=bars(x); X[s+'x']=x
H=lambda s,m=None:(lambda b:(np.histogram2d(b[:,1],b[:,0],(T,E),weights=b[:,2])[0],np.histogram2d(b[:,1],b[:,0],(T,E),weights=b[:,2]**2*4)[0]))(X[s] if m is None else X[s][m])
for per,e in (('none','E_none'),('B4C','E_none'),('3He','E_3He')):
    D,V=cube(per,T,E); D,V=D.sum(0),V.sum(0); M,VM=H(per); G,_=H(e); print('==',per)
    for k,n in((0,'soft'),(2,'hard')):
        print(n,'data   ',D[:,k]); print(n,'G4     ',M[:,k]); print(n,'edge   ',G[:,k]); r=D[:,k]/M[:,k]; print(n,'ratio  ',np.round(r,2)); print(n,'  err  ',np.round(r*np.sqrt(V[:,k]/D[:,k]**2+VM[:,k]/M[:,k]**2),2)); print(n,'D-G4   ',D[:,k]-M[:,k]); print(n,'D-G4-ed',D[:,k]-M[:,k]-G[:,k])
    lo=X[per+'x']['lo'][X[per][:,3].astype(int)]
    for l in np.unique(lo): h,v=H(per,lo==l); print('  hard from decade %8g'%l,h[:,2],'sum>1ms %.0f +- %.0f'%(h[3:,2].sum(),v[3:,2].sum()**.5))
for s in('E_none','E_nopb','E_3He','rg','bg','bg_he'):
    h,v=H(s); print(s,'soft',h[:,0],'hard',h[:,2],'hard>1ms %.1f +- %.1f'%(h[3:,2].sum(),v[3:,2].sum()**.5))
