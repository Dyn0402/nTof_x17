"""bd2.py -- (9) slope of B's tangent against the line that joins the B and D positions; own code"""
import pandas as pd,numpy as np; pd.set_option('display.width',220)
m=pd.read_parquet('cache/bd.parquet'); m['ms']=m.t_since_flash_ns/1e6; L=478.2
m['lx']=(m.x_local-15.75+m.x_local_D-15.5)/L; m['ly']=-(m.y_local_D-m.y_local)/L; m['dx']=m.tanx_D-m.lx; m['dy']=m.tany_D+m.ly; print('sign check: median |tany_D+ly|, |tany_D-ly|',m.dy.abs().median(),(m.tany_D-m.ly).abs().median(),'|b_tany-ly|',(m.b_tany-m.ly).abs().median(),(m.b_tany+m.ly).abs().median())
g=(m.dx.abs()<.1)&(m.dy.abs()<.1)&(m.t_since_flash_ns>26e6)&(m.b_v_state>14); print('lines',g.sum(),'corr b_tany,ly',np.corrcoef(m.b_tany[g],m.ly[g])[0,1]); s=1 if np.corrcoef(m.b_tany[g],m.ly[g])[0,1]>0 else -1; m['ry']=m.b_tany*s; m['wB']=m.wall_B.fillna(False).astype(bool); m['wD']=m.wall_D.fillna(False).astype(bool); m['both']=m.wB&m.wD
m.to_parquet('cache/bdm.parquet',index=False)
def fit(x,y,w=.35):
    k=abs(y-x)<w; x,y=x[k],y[k]; a,b=1.,0.
    for _ in range(30):
        r=y-a*x-b; s=max(1.4826*np.median(abs(r-np.median(r))),.01); k=abs(r)<2.5*s; a,b=np.polyfit(x[k],y[k],1)
    return a,b,s
def boot(x,y,n=60):
    r=np.random.default_rng(1); v=[fit(x[i],y[i])[0] for i in (r.integers(0,len(x),len(x)) for _ in range(n))]; return np.std(v)
V=[(24,40),(18,24),(14,18),(10,14),(8,10)]
line=(m.dx.abs()<.1)&(m.dy.abs()<.1); S={'bdrift: > 12 ms, all fits':line&(m.ms>12),'12-26 ms':line&m.ms.between(12,26),'> 26 ms':line&(m.ms>26),'> 26 ms, walls of B and D':line&(m.ms>26)&m.both,'> 26 ms, |miss| of the line > 30 mm':line&(m.ms>26)&((m.lx*239.1-(m.x_local-15.75)-1).abs()>30),'> 26 ms, b_clean':line&(m.ms>26)&m.b_clean}
R=[]
for n,k in S.items():
    for lo,hi in V:
        q=m[k&(m.b_v_state>=lo)&(m.b_v_state<hi)]
        for p,t in(('x',q.b_tanx),('y',q.ry)):
            x,y=q['l'+p].to_numpy(float),t.to_numpy(float); 
            if len(x)<40: continue
            a,b,sg=fit(x,y); R.append(dict(sample=n,v=f'{lo}-{hi}',view=p,n=len(x),slope=a,e=boot(x,y),off=b,core=sg,in01=np.mean(abs(y-x)<.1)))
R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv('bd_slopes.csv',index=False)
