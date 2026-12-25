"""Late lifetime per arm and per energy band: 26-79 ms, cosmics fixed from beam-off (+-2 % syst), tail of the capture component avoided. Slope against start time tests whether A's 32.7 ms is real."""
from et import *
from scipy.optimize import minimize
D,B=load3(); D2,B2=load(); D=pd.concat([D,D2]); NB=len(B)+len(B2); c,Tc=cosm()
for t0 in (26,30,36):
  for a in range(4):
    o=[]
    for lo,hi in((3.3,4.5),(4.5,6.5),(6.5,12),(3.3,12)):
        x=D[(D.arm==a)&(D.P>=lo)&(D.P<hi)&(D.t>=t0)&(D.t<79)].t.to_numpy(); k=((c.arm==a)&(c.P>=lo)&(c.P<hi)).sum()/Tc*NB*(79-t0); N=len(x)
        def f(p,k=k): 
            s,tau=p; d=(s*np.exp(-(x-t0)/tau)/(tau*(1-np.exp(-(79-t0)/tau)))+k/(79-t0)); return s+k-np.log(d).sum()
        r=[minimize(f,[N-k,29.],args=(k*q,),method='Nelder-Mead').x[1] for q in(1,1.02)]; s=N-k; g=lambda t:min(f([z,t]) for z in np.linspace(s-300,s+300,31)); h=.5; cur=(g(r[0]+h)+g(r[0]-h)-2*g(r[0]))/h**2; o.append(f'{r[0]:.1f}+-{cur**-.5:.1f}({r[1]-r[0]:+.2f})')
    print(t0,ARM[a],'3.3-4.5 | 4.5-6.5 | 6.5-12 | all:',o)
