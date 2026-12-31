"""does one common factor describe the slope differences and the arms? narrow sample, with the statistics of the simulation in the error"""
from full import *; from scipy.stats import chi2; from scipy.optimize import minimize_scalar
def run(q,N,ntr,lab):
    w=q.w.to_numpy()/N/q.L1.map(ntr).to_numpy()*q.L1.map(NA).to_numpy()*q.eff.to_numpy(); q=q.assign(W=w); q=q[q['T']]; B=[0,.1,.2,.3,.4,.5,2]
    def c2(d,g,v,nm):
        f=minimize_scalar(lambda f:((d-f*g)**2/(f*g+f*f*v)).sum()+np.log(f*g+f*f*v).sum(),bounds=(.3,5),method='bounded').x; c=((d-f*g)**2/(f*g+f*f*v)).sum(); print(f'{lab:26s} {nm:16s} factor {f:.2f} chi2 {c:.1f}/{len(d)-1} p {chi2.sf(c,len(d)-1):.3f} | data',d.astype(int).tolist(),'Geant4',g.round(1).tolist(),'+-',np.sqrt(v).round(1).tolist())
    for arms in ('ACD','A','C','D'):
        s=nw[nw.arm2.isin(list(arms))]; z=q[q.L2.isin(list(arms))]; b=np.digitize(z.R,B)-1; g=np.array([z.W[b==i].sum() for i in range(6)]); v=np.array([(z.W[b==i].groupby(z.id[b==i]).sum()**2).sum() for i in range(6)]); c2(np.histogram(s.R,B)[0].astype(float),g,v,'slopes '+arms)
    z=[q[q.L2==a] for a in 'ABCD']; c2(np.array([(nw.arm2==a).sum() for a in 'ABCD'],float),np.array([x.W.sum() for x in z]),np.array([(x.W.groupby(x.id).sum()**2).sum() for x in z]),'arms A B C D')
    x=q[q.L2!='B']; e=x.ke; print('    energy at the gas, share <.9 MeV %.2f; off(>.2) share by energy <.9 / .9-1.5 / >1.5:'%(x.W[e<.9].sum()/x.W.sum()),[round(np.average(x.R[k]>.2,weights=x.W[k]),2) for k in (e<.9,e.between(.9,1.5),e>1.5)])
if __name__=='__main__':
    fl=sorted(x[:-6] for x in glob.glob('full/f12_*_n.txt')); D=[('complete',*get(fl))] if fl else []; fx,Nx=get(X); cnt=lambda d,a:((d.arm=='DBAC'.index(a))&d.tr&d.ok&(d.c<20)).sum(); ntr={a:cnt(fx,a)/Nx for a in 'ABCD'}
    for nm,p in (('turned r2','r2'),('as born u2','u2')): D.append((nm,*get(sorted(x[:-6] for x in glob.glob(N6+f'/sim/{p}_*_n.txt')))))
    for nm,d,N in D: run(pairs(d),N,ntr,nm)
