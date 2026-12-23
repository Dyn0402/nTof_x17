"""kappa with position-dependent tan offsets: w = k j + smooth a(u,v). Tests whether offset gradients leak into the slope."""
import sys;sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/gaps')
import numpy as np,json,gap_lines as GL
kw={a:json.load(open(f'/media/ucla/work/ntof_pass1/bundles/pf/{a}_E2_cos/bundle.json'))['kw'] for a in 'ACD'}
def cols(u,v,deg):
    u,v=u/200,v/200
    return np.stack([u**i*v**k for i in range(deg+1) for k in range(deg+1-i)],1)
def fit(d,p,deg,idx=None):
    i=np.arange(len(d['j'])) if idx is None else idx
    j,w,u,v=(d[k][i] for k in('j','w','u','v'));s=np.sign(np.sum(j*w));w=s*w;X=np.c_[j,cols(u,v,deg)]
    m=np.abs(j)<.5
    for _ in range(5):
        c,*_=np.linalg.lstsq(X[m],w[m],rcond=None);r=w-X@c;m=(np.abs(j)<.5)&(np.abs(r)<3*1.4826*np.median(np.abs(r[m])))
    return c[0],1.4826*np.median(np.abs(r[m])),c
rng=np.random.default_rng(1);D={}
for a in 'DAC':
    d=GL.load(a);np.savez(f'lines_{a}.npz',**{f'{p}_{k}':v for p in 'xy' for k,v in d[p].items()})
    for p in 'xy':
        q=d[p];n=len(q['j']);vh=1/np.mean(1/q['vt']);out=[]
        for deg in(0,1,2,3):
            k,s,_=fit(q,p,deg);e=np.std([fit(q,p,deg,rng.integers(0,n,n))[0] for _ in range(20)]);out.append(f'deg{deg}: k {k:.3f}+-{e:.3f} v {k*kw[a][p]*vh:.2f} rms {s:.3f}')
        print(a,p,n,' | '.join(out), '| corr(j,u) %.2f corr(j,v) %.2f'%(np.corrcoef(q['j'],q['u'])[0,1],np.corrcoef(q['j'],q['v'])[0,1]))
