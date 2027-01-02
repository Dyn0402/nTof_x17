"""resp.py RUN -- recovery of injected template pulses (3-7 MeV, first 14 bunches) against time: (J - S)/injected, mean baseline after the flash, and the hydrogen edge of the height amplitude in single, double and triple bunches (bars averaged without weights)"""
import sys; from common import *; import gain2
r=int(sys.argv[1]); z=np.load(f'r_{r}.npz'); MV=z['MV']; W=[(0,2),(2,5),(5,8),(8,11),(11,14),(14,17),(17,19),(19,23)]; K0=3; A=z['LST']; K=z['TK']; s=K[:,0]==1; cb=K[s][:,1].astype(int); ub=pd.unique(A['b']); cl=dict(zip(ub,cb)); u14=ub[:14]; A=A[np.isin(A['b'],u14)]; ca=np.array([cl[x] for x in A['b']])
def hard(h,b): c=np.r_[0,np.cumsum(h)]; e=[np.log(float(sc.plastic_mV(x,b,run=r))) for x in(3.,7.)]; return np.interp(e[1],np.log(MV),c)-np.interp(e[0],np.log(MV),c)
for c in(0,1):
    for a,b_ in W:
        o=[]; 
        for am,nm in((1,'f'),(0,'h')):
            J=J0=S=0.
            for i,b in enumerate(BAR):
                q=(A['bar']==i)&(ca==c)&(A['t']>=TB[a]*1e3)&(A['t']<TB[b_]*1e3); E=sc.plastic_MeV(A[nm][q].astype(float),b,run=r)[0]; S+=((E>3)&(E<7)).sum(); J+=hard(z['H_J'][am,c,i,K0+a:K0+b_].sum(0),b); J0+=hard(z['H_J0'][am,c,i,K0+a:K0+b_].sum(0),b)
            o+=[(J-S)/J0,(J+S)**.5/J0]
        g=[]
        for k in('S','M','M3'):
            x=np.array([gain2.scan(z['H_'+k][0,c,i,K0+a:K0+b_].sum(0),z['H_'+k][0,c,i,K0+19:K0+23].sum(0),MV,BAR[i],r)[0] for i in range(8)]); g+=[np.nanmean(x),np.nanstd(x)/8**.5]
        print(r,'par ded'.split()[c],'%5.0f-%5.0f us'%(TB[a],TB[b_]),'response fit %.3f+-%.3f height %.3f+-%.3f'%tuple(o),'| edge S %.3f(%.3f) M %.3f(%.3f) M3 %.3f(%.3f)'%tuple(g))
B=z['BASE']; print('baseline mV at 5,10,20,50,100,200,400 us: par',np.median(B[B[:,1]==0][:,4:],0).round(1),'ded',np.median(B[B[:,1]==1][:,4:],0).round(1),'largest bar median',np.max([np.median(B[(B[:,1]==1)&(B[:,2]==i)][:,4:],0) for i in range(8)],0).round(1))
