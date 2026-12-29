from h4b import *
for E in((7.5,12.),(8.,13.),(3.3,7.5)):
    t,r,n=fit(t=(20,79),E=E,tail=E[0]<7,res=True); print(E,'residuals (sigma) from 20 ms'); print(np.round(r,1)); f=np.abs(np.fft.rfft(r))**2/len(r); print(' power at 1/ms',np.round(np.fft.rfftfreq(len(r))[np.argsort(f)[-4:]],3),np.sort(f)[-4:].round(1))
    for c in((0,),(1,)): 
        D=B.data(E=E,t=(20,79),cls=c); print(c,D['n'].sum(),D['acc'].sum())
D=B.data(E=(8.,13.),t=(20,79)); print(D['n'][:59].astype(int)); print(np.round(D['acc'],0)); print('per 4 MeV-bin overall chi2 by bar')
for b in range(8):
    D=B.data(E=(8.,13.),t=(20,79),bars=[b]); n=D['n']; T=D['T']; e=expo(T,29.2); A=np.c_[e,np.ones(59)]; w=1/np.maximum(n,1); p=np.linalg.solve(A.T*w@A,A.T*w@n); print(b,int(n.sum()),'chi2 %.0f/57'%((n-A@p)**2*w).sum(), np.round(((n-A@p)*w**.5)[:20],1))
