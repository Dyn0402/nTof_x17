"""miss.py -- (b) constant missing part M from target ratios: data = g (S + M). Scan of input ratios and simulation errors."""
import numpy as np,sys
S=dict(n=(5.17,.30),b=(7.33,.30),h=(13.30,.48)) if len(sys.argv)<2 else dict(n=(5.34,.31),b=(10.24,.32),h=(13.07,.38))  # argument: with slow neutrons for every target
X=np.arange(-3.5,120,.05); sy=.10  # 10 % per target systematic of the simulated target part (place, vessel)
def chi(use,sys_=True):
    c=0
    for a,b,r,e in use:
        A,B=S[a],S[b]; va=((A[1]/(A[0]+X))**2+(B[1]/(B[0]+X))**2); 
        if sys_: va+=(sy*(A[0]-3.3)/(A[0]+X))**2+(sy*(B[0]-3.3)/(B[0]+X))**2
        c=c+np.log((A[0]+X)/(B[0]+X)/r)**2/(e**2+va)
    return c
H15=('h','n',1.54,.395); B8=('b','h',.809,.101); R={'3He/none July':[H15],'B4C/3He July':[B8],'both July':[H15,B8],'Nov 1.61':[('h','n',1.61,.03)],'Nov 1.61 +-15 % for other vessel':[('h','n',1.61,.15)],'Nov 1.8 (clipping) +-15 %':[('h','n',1.8,.15)],'July both + Nov +-15 %':[H15,B8,('h','n',1.61,.15)]}
for k,u in R.items():
    c=chi(u); i=c.argmin(); ok=X[c<c[i]+1]; z=np.interp(0,X,c); g=28.33/(S['h'][0]+X[i]); print(f'{k:36s} M {X[i]:5.1f} ({ok[0]:.1f}-{ok[-1]:.1f}) chi2min {c[i]:.2f}  M=0: dchi2 {z-c[i]:.1f} ({np.sqrt(max(z-c[i],0)):.1f} sigma)  scale of the data left {g:.2f}')
print('measured ratio -> M:',{r:round((13.3-r*5.17)/(r-1),1) for r in(1.04,1.2,1.54,1.61,1.8,2.29,2.57)})
print('expected added charge from data, (r-1)/r x 28.3:',{r:round(28.3*(r-1)/r,1) for r in(1.04,1.54,1.61,2.29)})
# alternative without M: the simulated capsule part too large by k
print('no M, data/sim target part scale k for r=1.54: k*8.13/5.17=.54 ->',round(.54*5.17/8.13,2),'; Nov .61 ->',round(.61*5.17/8.13,2),'then B4C/3He =',round((5.17+.34*2.15)/(5.17+.34*8.13),2))
