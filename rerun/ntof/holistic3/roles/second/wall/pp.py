"""pp.py <gamma tag> <pair tag> <alpha> -- hard singles (3-7 MeV) and wall + plastic pairs per 1e6 decays: gamma source, internal pairs, and P with and without them"""
import sys,numpy as np,pandas as pd
WM=np.array([40/125,37/122,29/85,40/120]); rng=np.random.default_rng(1); sm=lambda x:x*(1+.06*rng.standard_normal(x.shape)/np.sqrt(np.maximum(x,.05)))
def eff(t,lo=3.,hi=7.):
    d=pd.read_parquet(f'wall/sim/{t}_arms.parquet'); N=pd.read_csv(f'wall/sim/{t}_skim.csv').events[0]; p=sm(d[['pL','pR']].to_numpy()).max(1); g=sm(d[['g0','g1','g2','g3']].to_numpy()).max(1); s=(p>=lo)&(p<hi); h=s&(g>WM[d.arm]); return s.sum()/N*1e6,h.sum()/N*1e6,s.sum(),h.sum(),(h&(d.gap>0)).sum()/max(h.sum(),1)
if __name__=='__main__':
    a=float(sys.argv[3])
    for lo,hi in((3,7),(2,2.5),(3,3.6),(3.6,4.4),(4.4,5.2),(5.2,6.4),(6.4,9)):
        G=eff(sys.argv[1],lo,hi); I=eff(sys.argv[2],lo,hi); r=(G[1]+a*I[1])/(G[0]+a*I[0]); print(f'{lo}-{hi}: gamma singles {G[0]:.0f} pairs {G[1]:.1f} (n {G[3]}, tracked {G[4]:.2f}) P {G[1]/G[0]:.3f} | internal x alpha singles {a*I[0]:.1f} pairs {a*I[1]:.1f} (n {I[3]}, tracked {I[4]:.2f}) | P with {r:.3f}, pairs x{1+a*I[1]/max(G[1],1e-9):.2f}')
