"""v_ang response to a v change in TIME at fixed place (the gap cannot change): dln v_ang/dln T_time must be -1 if v_ang is faithful. vs space."""
from cc import *
import gap_lines as GL
rng=np.random.default_rng(1); Z=np.load('out/tmaps.npz'); 
for arm in 'ACD':
    D=GL.load(arm); b=json.load(open(GL.W/f'ntof_pass1/bundles/pf/{arm}_E2_cos/bundle.json')); kw=b.get('kw') or b['angle_constants']['kw']
    for p in 'xy':
        M=Z[arm+p]; d=D[p]; i=np.clip(np.round((d['u']+187.5)/25).astype(int),0,15); j=np.clip(np.round((d['v']+187.5)/25).astype(int),0,15); s=M[i,j]; vt=d['vt']
        ok=np.isfinite(s)&(s>550)&(s<1300); W=d['w']*vt*kw[p]; J=d['j']; ls=np.log(s/np.median(s[ok])); lt=np.log(vt/np.median(vt[ok]))
        sg=np.sign(np.sum(J*W)); W=W*sg
        # W = J*v0*(1 + A*lt - B*ls)+offsets ; robust LSQ
        def fit(q):
            X=np.c_[J,J*lt,-J*ls,np.ones(len(J)),lt,ls][q]; y=W[q]; m=(np.abs(J[q])<.5)
            for _ in range(5):
                a=np.linalg.lstsq(X[m],y[m],rcond=None)[0]; r=y-X@a; m=(np.abs(J[q])<.5)&(np.abs(r)<3*1.4826*np.median(np.abs(r[m])))
            return a[0],a[1]/a[0],a[2]/a[0]
        q=np.flatnonzero(ok); a=fit(q); e=np.std([fit(rng.choice(q,len(q))) for _ in range(40)],axis=0)
        print(f'{arm}{p} n={len(q)} rms ln v_t(time)={lt[ok].std():.3f} rms ln T(space)={ls[ok].std():.3f} | v0={a[0]:.2f}  time exponent {a[1]:.2f}+-{e[1]:.2f} (faithful=1)  space exponent {a[2]:.2f}+-{e[2]:.2f} (gas=1, gap~0.4, gap at fixed v=0)',flush=True)
