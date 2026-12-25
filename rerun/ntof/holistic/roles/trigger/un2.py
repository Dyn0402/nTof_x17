"""un2.py -- capture-like / 12B decomposition of single-arm trigger rates with and without a track. 12B template = 45-74 ms after cosmics; rates per 1e12 p [Hz]"""
import numpy as np,pandas as pd
Z=np.load('un1.npz'); E=Z['E']; P=Z['P']/1e12; dt=np.diff(E)*1e-3; tm=.5*(E[1:]+E[:-1]); TAU=29.14
dec=lambda a,b:TAU*(np.exp(-a/TAU)-np.exp(-b/TAU)); D=dec(E[:-1],E[1:])/(np.diff(E)); late=E[:-1]>=45
def R(k): h=Z[k]; return h[0]/P/dt[:,None], np.sqrt(h[1])/P/dt[:,None]
if __name__=='__main__':
    print('all kHz',(R('all')[0][:,0]/1e3).round(3)); cos=25/ (Z['P']/1e12)  # placeholder
    nb=277341-15500; o=[]; 
    for a in 'ABCD':
        T=pd.DataFrame(dict(lo=E[:-1],hi=E[1:]))
        for s,l in ((1,'trk'),(0,'notrk'),):
            r,e=R(f'{a}|{s}|n'); r=r[:,0]; e=e[:,0]; A=(r*D/e**2)[late].sum()/(D**2/e**2)[late].sum(); T[l]=r; T[l+'_cap']=r-A*D; T[l+'_e']=np.hypot(e,.02*A*D)
        T['f']=T.trk/(T.trk+T.notrk); T['f_cap']=T.trk_cap/(T.trk_cap+T.notrk_cap); h1,h0=R(f'{a}|1|hi'),R(f'{a}|0|hi'); T['hi_rate']=h1[0][:,0]+h0[0][:,0]; T['hi_f']=h1[0][:,0]/T.hi_rate; T['hi_fe']=np.sqrt(T.hi_f*(1-T.hi_f)/(T.hi_rate/((h1[1][:,0]**2+h0[1][:,0]**2)/T.hi_rate)))
        print(a); print(T.round(3).to_string())
