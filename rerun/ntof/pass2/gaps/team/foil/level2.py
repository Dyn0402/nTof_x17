"""level2.py -- n_TOF - bench in D over common 50 mm cells, every bench run, map anchored so that it reproduces the measured gap on the measured sample (closure); bootstrap over events. Same for C and A as controls."""
from fl import *; import map2,bmap,gap_lines as GL,pandas as pd
F=np.arange(-200,201,50.); a=.6; rng=np.random.default_rng(5)
def cells(D,G,minn,i0=None):
    T=np.full((8,8),np.nan); N=np.zeros((8,8)); idx=np.arange(len(D['u'])) if i0 is None else i0; i,j=np.digitize(D['v'][idx],F)-1,np.digitize(D['u'][idx],F)-1
    for y in range(8):
        for x in range(8):
            k=idx[(i==y)&(j==x)]; N[y,x]=len(k)
            if len(k)<minn: continue
            if len(k)>600: k=k[:600]
            t=[G.fit(np.median(D[p][k],0))[1] for p in 'XY']
            if abs(t[0]-t[1])<120 and 450<np.mean(t)<1450: T[y,x]=np.mean(t)
    return T,N
W=lambda M,q:np.nansum(np.where(np.isfinite(M),M*q,0))/np.sum(np.where(np.isfinite(M),q,0))
H0=pd.read_csv(R/'rerun/ntof/pass2/gaps/results/gap_bench_halves.csv'); GN={'A':27.95,'C':28.6,'D':26.1}
DET={'A':3,'C':6,'D':7}; left=np.arange(8)[None,:]<4
for arm in 'DCA':
    d=map2.ev(arm); G=fitter(arm); L=GL.load(arm); P=np.concatenate([np.c_[L[p]['v'],L[p]['u']] for p in 'xy']); w=np.histogram2d(P[:,0],P[:,1],[F,F])[0]; Gb=fitter(arm,32)
    for row in H0[H0.arm==arm].row.unique():
        b,_=bmap.ev(bmap.B/row/f'mx17_{DET[arm]}/col.npz'); h=H0[(H0.arm==arm)&(H0.row==row)]; g0=np.average(h.gap,weights=1/h.gap_err**2)
        o=[]
        for r in range(9):
            i0=None if r==0 else rng.integers(0,len(d['u']),len(d['u'])); i1=None if r==0 else rng.integers(0,len(b['u']),len(b['u']))
            if arm!='D' and r: i0=rng.permutation(len(d['u'])) if r==1 else i0
            Tn,_=cells(d,G,60,i0); Tb,Nb=cells(b,Gb,20,i1); gn=GN[arm]*Tn**a/W(Tn**a,w); gb=g0*Tb**a/W(Tb**a,Nb); D=gn-gb; k=np.isfinite(D); LL=np.broadcast_to(left,D.shape)
            o.append([D[k].mean(),D[k&LL].mean(),D[k&~LL].mean(),D[k].std(),k.sum(),np.nanmean(gn)])
        o=np.array(o); print(arm,row[:26],'g0 %.2f'%g0,'plain %.2f'%(GN[arm]-g0),'| common cells %d mean %.2f +- %.2f, x<0 %.2f +- %.2f, x>0 %.2f +- %.2f, rms %.2f | n_TOF area mean %.2f'%(o[0,4],o[0,0],o[1:,0].std(),o[0,1],o[1:,1].std(),o[0,2],o[1:,2].std(),o[0,3],o[0,5]),flush=True)
