"""hyd.py -- control with known composition: the 2.223 MeV hydrogen photon (Compton edge 1.98 MeV). Partner plastics / walls of tags against the tag energy, 1-20 ms: if single photons had instrumental partners, the partner counts would show the same step at the edge as the tags."""
from lib10 import *; import sys; EB=np.array([1.0,1.2,1.4,1.6,1.8,2.0,2.2,2.4,2.6,2.8,3.0,3.5,4,5,7])
for r,TM in((224345,(3,20)),(224570,(6,20))):
    d=load(r); m=(d['T']>TM[0]-.01)&(d['T']<TM[1]+.01); K,C,E,t=[d[k][m] for k in('K','C','E','T')]; C=C.astype(int); z=np.load(f'run/x_{r}.npz'); o=np.zeros((8,24)); n=np.zeros(len(EB)-1); S=np.zeros((4,len(EB)-1)); A=S.copy()
    for a in range(8):
        for c in range(24):
            if ARM(c)==a//2: continue
            q=z['x'][(z['ct'][z['i']]==a)&(z['cp']==c)]; o[a,c]=0
        # offsets of beam.py were removed from x: recompute from the pairs of hard tags
    d2={k:d[k][m] for k in('K','C','E','T')}; o,_=offs(d2,2.5,7.); o=np.nan_to_num(o)
    PK=[K[(C==c)&(E>TH(np.array(c)))] for c in range(24)]
    for a in range(8):
        q=(C==a)&(E>EB[0])&(E<EB[-1]); k,e=K[q],E[q]; b=np.digitize(e,EB)-1; n+=np.bincount(b,minlength=len(n))
        for c in range(24):
            if ARM(c)==a//2: continue
            cnt=lambda lo,hi:np.searchsorted(PK[c],k+o[a,c]+hi)-np.searchsorted(PK[c],k+o[a,c]+lo); kk=int(kind(np.array(a),np.array(c))); S[kk]+=np.bincount(b,cnt(-W,W),minlength=len(n)); A[kk]+=F*np.bincount(b,cnt(-SB[1],-SB[0])+cnt(SB[0],SB[1]),minlength=len(n))
    print(r,'ms',TM); dE=np.diff(EB)
    for i in range(len(n)): s=S[:,i]-A[:,i]; e=np.sqrt(S[:,i]+F*A[:,i]); print('  %.1f-%.1f tags/MeV %9.0f'%(EB[i],EB[i+1],n[i]/dE[i]),' partners/MeV P %7.0f+-%4.0f W %7.0f+-%4.0f'%((s[0]+s[1])/dE[i],np.hypot(e[0],e[1])/dE[i],(s[2]+s[3])/dE[i],np.hypot(e[2],e[3])/dE[i]),' share % P nb op W nb op',np.round(100*s/n[i],3),'+-',np.round(100*e/n[i],3),' acc %.2f'%(100*A[:,i].sum()/n[i]))
