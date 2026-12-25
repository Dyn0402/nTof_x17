"""Energy against scattering, tracks >= 25 ms (12B), chambers A and C.  delta = horizontal tangent minus the tangent of the line from the source at the same place (dedx/lever_cmp.py inputs, straight-line fit).  Plastic energy: 12B response of this folder; E*cos = per unit path."""
import sys; sys.path.insert(0,'../dedx'); from lib import *; from scipy.stats import spearmanr
import pyarrow.parquet as pq
print(pq.read_schema('../dedx/trkscint.parquet').names)
M=pd.read_parquet('../dedx/trkscint.parquet'); M=M[(M.tanx.abs()<.45)&(M.tany.abs()<.45)&(M.x_local.abs()<170)&(M.y_local.abs()<170)&M.t_since_flash_ns.between(25e6,80e6)]
def rob(x,y):
    m=np.ones(len(x),bool)
    for _ in range(6): p=np.polyfit(x[m],y[m],1); r=y-np.polyval(p,x); m=abs(r)<.15
    return r
rows=[]; B=[0,.02,.04,.06,.09,.13,.18,.25,.4]
S=pd.read_parquet('../dedx/lever_sim_12B.parquet')
for a in 'AC':
    d=M[M.arm==a]; r=rob(d.x_local.to_numpy(float),d.tanx.to_numpy(float)); E=d.Epl.to_numpy(float); c=1/np.sqrt(1+d.tanx**2+d.tany**2).to_numpy(); s=S[S.arm=={'A':2,'C':3}[a]]; print(a,len(d),len(s),'spearman(E,|delta|) data %.4f'%spearmanr(E[E>=3.3],abs(r)[E>=3.3])[0],'sim %.4f+-%.4f'%(spearmanr(s.E[s.E>=3.3],abs(s.rh)[s.E>=3.3])[0],len(s)**-.5))
    for lo,hi in zip(B[:-1],B[1:]):
        m=(abs(r)>=lo)&(abs(r)<hi)&(E>=3.3); k=(abs(s.rh)>=lo)&(abs(s.rh)<hi)&(s.E>=3.3); g=lambda x:(np.mean(x),np.std(x)/len(x)**.5,np.mean(x>5.5)); u,v=g(E[m]),g(s.E[k]); rows.append((a,lo,hi,m.sum(),k.sum(),*u,*v,np.mean(E[m]*c[m])))
R=pd.DataFrame(rows,columns='arm lo hi n nsim mean e hi55 s_mean s_e s_hi55 mean_path'.split()); print(R.round(4).to_string()); R.to_csv('q5.csv',index=False)
