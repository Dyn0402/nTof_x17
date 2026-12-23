"""local v_ang vs local T from two-chamber lines: assign each line the pooled-cosmic T map at its (x,y), then slope dx/dt/j in T bins."""
from cc import *
import gap_lines as GL
rng=np.random.default_rng(1)
def tmap(arm,p,step=25,half=25):
    z=np.load(f'out/pool_{arm}.npz'); x=199.29-z['x_cen']; y=z['y_cen']-199.29; vr=z['vfit']/z['vfit'].mean()
    ok=(z[p+'_nsig']>=5)&(z[p+'_ncl']==1)&~z[p+'_sat'].astype(bool); c=np.arange(-187.5,188,step); M=np.full((len(c),len(c)),np.nan); C=M.copy()
    for i,a in enumerate(c):
        for j,b in enumerate(c):
            k=np.flatnonzero(ok&(np.abs(x-a)<half)&(np.abs(y-b)<half))
            if len(k)<60: continue
            k=rng.choice(k,min(len(k),1500),False); r=box(z[p+'_S'][k],arm); M[i,j]=r[1]; C[i,j]=len(k)
    return c,M,z['vfit'].mean()
if __name__=='__main__':
    out={}
    for arm in 'ACD':
        D=GL.load(arm); b=json.load(open(GL.W/f'ntof_pass1/bundles/pf/{arm}_E2_cos/bundle.json')); kw=b.get('kw') or b['angle_constants']['kw']
        for p in 'xy':
            c,M,v0=tmap(arm,p); out[f'{arm}{p}']=M; out['c']=c; d=D[p]
            i=np.clip(np.round((d['u']+187.5)/25).astype(int),0,15); j=np.clip(np.round((d['v']+187.5)/25).astype(int),0,15); T=M[i,j]*v0/d['vt']   # local T at that time
            # strip speed per track: w*kw*vt = v_ang * j
            ok=np.isfinite(T)&(T>550)&(T<1300); e=np.quantile(T[ok],np.linspace(0,1,5 if arm=='D' else 9)); R=[]
            for q in range(len(e)-1):
                m=ok&(T>=e[q])&(T<=e[q+1]); W=(d['w']*d['vt']*kw[p])[m]; J=d['j'][m]; k=GL.kappa(J,W); er=np.std([GL.kappa(J[s],W[s]) for s in (rng.integers(0,m.sum(),m.sum()) for _ in range(30))]); Tb=box(d['S'][m],arm)[1]
                R.append((np.median(T[m]),Tb,k,er)); print(f'{arm}{p} n={m.sum():5d} Tmap={R[-1][0]:5.0f} Tbox(lines)={Tb:5.0f} v_ang={k:5.2f}+-{er:4.2f} v*T={k*Tb/1e3:5.2f}+-{er*Tb/1e3:4.2f}')
            R=np.array(R); f,cv=np.polyfit(np.log(R[:,1]),np.log(R[:,2]),1,w=R[:,2]/R[:,3],cov='unscaled'); print(f'  {arm}{p} dln v/dln T = {f[0]:.2f} +- {cv[0,0]**.5:.2f}',flush=True)
    np.savez('out/tmaps.npz',**out)
