"""cand2.py -- as cand.py, chi2 minimised over the scale of the hard end (0.92-1.08) and beam-edge amplitude 0-1.5; elements alone and Al + one more; H free. 5 % scale prior."""
src=open('cand.py').read().split("A_={")[0]; exec(src.split('"""',2)[2]); from scipy.optimize import nnls
SC=(.92,.96,1.,1.04,1.08); DD={(p,s):[x.sum((0,1)) for x in data(p,s)] for p in per3 for s in SC}; a={p:temp(p,lambda x:x['e']>0) for p in per3}; b={p:temp('E_'+p,lambda x:x['e']>0) for p in per3}; h={p:temp(p,isH)[0].sum((0,1)) for p in per3}; mix={p:temp(p,lambda x:~isH(x))[0].sum((0,1)) for p in per3}
def best(p,zs,sp=.05):
    o=(1e9,)
    for s in SC:
        for e in (0.,.5,1.,1.5):
            d,v=DD[p,s]; m=a[p][0].sum((0,1))+e*b[p][0].sum((0,1)); vv=v+a[p][1].sum((0,1))+e*e*b[p][1].sum((0,1))+(.03*d)**2; A=np.array([*(mix[p] if z=='mix' else TZ[z] for z in zs),h[p],-h[p]])/np.sqrt(vv); y=d-m
            if zs==('mix',) or 'mix' in zs: pass
            f,r=nnls(A.T,y/np.sqrt(vv)); c=r*r+((s-1)/sp)**2+((e-1)/.5)**2
            if c<o[0]: o=(c,s,e,f[:len(zs)],f[-2]-f[-1])
    return o
for zs in [('mix',)]+[(z,) for z in(13,14,17,20,24,25,26,28,29,7)]+[(13,14),(13,20),(13,26),(14,26),(17,14)]:
    r={p:best(p,zs) for p in per3}; print('+'.join(EL.get(z,z) for z in zs).ljust(7),' '.join(f'{p}: chi2 {r[p][0]:.0f} scale {r[p][1]} edge {r[p][2]} H {1+r[p][4]:.2f} |' for p in per3),'sum %.0f'%sum(r[p][0] for p in per3), 'hard counts',[[round(float(k*(mix[p] if z=='mix' else TZ[z])[HA].sum())) for k,z in zip(r[p][3],zs)] for p in per3])
