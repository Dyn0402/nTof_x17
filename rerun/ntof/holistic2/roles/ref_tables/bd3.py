"""bd3.py -- (9) likelihood estimator of the slope (Gauss + flat background from the data), finer velocity bins, halves, and the A-C reference"""
import pandas as pd,numpy as np; from scipy.optimize import minimize; pd.set_option('display.width',220)
def ml(x,y):
    """y = a x + b + Gauss(s) with a flat part in |y - x| < 0.5"""
    k=abs(y-x)<.5; x,y=x[k],y[k]
    def L(p,x,y): a,b,ls,q=p; f=1/(1+np.exp(-q)); s=np.exp(ls); r=y-a*x-b; return -np.log(f*np.exp(-.5*(r/s)**2)/(s*2.5066)+(1-f)).sum()
    o=minimize(L,[.95,0,np.log(.08),1.5],args=(x,y),method='Nelder-Mead',options=dict(maxiter=1500)); r=np.random.default_rng(2); v=[]
    for _ in range(40): i=r.integers(0,len(x),len(x)); v.append(minimize(L,o.x,args=(x[i],y[i]),method='Nelder-Mead',options=dict(maxiter=400)).x)
    v=np.array(v); return o.x[0],v[:,0].std(),o.x[1],v[:,1].std(),np.exp(o.x[2]),1/(1+np.exp(-o.x[3]))
R=[]; add=lambda n,x,y:R.append(dict(zip(('sample','n','slope','e','off','e_off','sigma','good'),(n,len(x),*ml(np.asarray(x,float),np.asarray(y,float))))))
c=pd.read_parquet('cache/ac.parquet'); L=479.; best=None
for off in (0,):
    c['lx']=(c.x_local-15.5+c.x_local_o-15.5)/L; c['ly']=(c.y_local-c.y_local_o)/L; sg=np.sign(np.corrcoef(c.tany[(c.tanx-c.lx).abs()<.05],c.ly[(c.tanx-c.lx).abs()<.05])[0,1]); so=-sg
    for n,k in (('A-C 12-26 ms',c.t_since_flash_ns<26e6),('A-C > 26 ms',c.t_since_flash_ns>26e6)):
        g=c[k&((c.tanx-c.lx-np.median((c.tanx-c.lx)[(c.tanx-c.lx).abs()<.1])).abs()<.1)&((sg*c.tany-c.ly).abs()<.1)]; add(n+' C x',g.lx,g.tanx_o); add(n+' C y',g.ly,so*g.tany_o)
        g=c[k&((c.tanx_o-c.lx).abs()<.1)&((so*c.tany_o-c.ly).abs()<.1)]; add(n+' A x',g.lx,g.tanx); add(n+' A y',g.ly,sg*g.tany)
m=pd.read_parquet('cache/bdm.parquet'); g=m[(m.dx.abs()<.1)&(m.dy.abs()<.1)]; l=g[g.ms>26]
for lo,hi in ((24,40),(18,24),(14,18),(10,14),(8,10)):
    for n,q in (('> 12',g),('> 26',l)): q=q[(q.b_v_state>=lo)&(q.b_v_state<hi)]; add(f'B x {n} ms v {lo}-{hi}',q.lx,q.b_tanx)
    q=l[(l.b_v_state>=lo)&(l.b_v_state<hi)]; add(f'B y > 26 ms v {lo}-{hi}',q.ly,q.ry)
for lo,hi in ((14,16),(16,18)): q=l[(l.b_v_state>=lo)&(l.b_v_state<hi)]; add(f'B x > 26 ms v {lo}-{hi}',q.lx,q.b_tanx)
q=l[(l.b_v_state>=14)&(l.b_v_state<18)]; 
for n,k in (('even runs',q.run%2==0),('odd runs',q.run%2==1),('runs < 118',q.run<118),('runs >= 118',q.run>=118),('line tan > 0',q.lx>0),('line tan < 0',q.lx<0),('v_sd < 0.8',q.b_v_sd<.8),('v_sd > 0.8',q.b_v_sd>=.8),('< 60 s after recharge',q.b_since_recharge_s<60),('> 60 s',q.b_since_recharge_s>=60)): add('B x > 26 ms v 14-18, '+n,q.lx[k],q.b_tanx[k])
R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv('bd_ml.csv',index=False)
z=R[R['sample'].str.match(r'B x > 26 ms v \d+-\d+$')].head(5); w=1/z.e**2; mu=(z.slope*w).sum()/w.sum(); print('x, > 26 ms: mean %.3f +- %.3f chi2 %.1f / 4'%(mu,w.sum()**-.5,((z.slope-mu)**2*w).sum())); z=R[R['sample'].str.startswith('B x > 12')]; w=1/z.e**2; mu=(z.slope*w).sum()/w.sum(); print('x, > 12 ms: mean %.3f +- %.3f chi2 %.1f / 4'%(mu,w.sum()**-.5,((z.slope-mu)**2*w).sum())); z=R[R['sample'].str.startswith('B y')]; w=1/z.e**2; mu=(z.slope*w).sum()/w.sum(); print('y, > 26 ms: mean %.3f +- %.3f chi2 %.1f / 4'%(mu,w.sum()**-.5,((z.slope-mu)**2*w).sum()))
