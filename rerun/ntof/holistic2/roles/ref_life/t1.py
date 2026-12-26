from base import *
print('beam-off s',TOFF,'windows',len(bw),'q',QQ.sum(),'mean i8',(I8*NB.sum(1)).sum()/NB.sum())
# short windows: 60-79 plastic counts compared to run median
lc=bw[[f'LC{i}' for i in range(4)]].sum(axis=1); med=lc.groupby([bw.run,cl.loc[bw.index]]).transform('median') if False else lc.groupby([bw.run,(bw.q>.86)]).transform('median'); r=lc/med
print('windows with LC< .3 .5 .7 of the run median',[(r<x).sum() for x in(.3,.5,.7)],'sigma expected',(1/med.median()**.5).round(3)); print('high >1.5,2',(r>1.5).sum(),(r>2).sum())
E8=(3.3,7.5)
def go(lab,a8=11.02,ea=1.63,**k):
    kw={x:k.pop(x) for x in list(k) if x in('free_n','free_c','tail','nfix','n_pri')}; d=data(**k); o=fit(d['n'],None,d['T'],d['cos']+a8*d['x8'],ec=ea*d['x8'],extra=d['acc'],**kw); print(f"{lab:36s} tau {o['tau']:.3f}+-{o['err']:.3f} chi2 {o['chi2']:.0f}/{o['ndf']} n {o['n']:.2f} A8eq {(o['c']-d['cos'])/d['x8']:.2f}+-{o['ec']/d['x8']:.2f}",flush=True); return o
if __name__=='__main__':
    d=data(); print('per window: cos Hz',d['cos']/d['nb']*1e3,'x8',d['x8']/d['nb']*1e3,'events',d['n'].sum(),'acc',d['acc'].sum())
    go('base power'); go('base maxwell',tail='maxw'); go('A8 fixed',ea=0); go('A8=0',a8=0,ea=0); go('A8=16',a8=16,ea=0)
    go('const free',free_c=True); go('const free, n=4',free_c=True,free_n=False); go('const free n4 maxw',free_c=True,free_n=False,tail='maxw')
    for t in(12,15,18,22,25,30,35,40): go(f't0 {t}',t=(t,79)); 
    for t in(12,15,18,22,25,30,35): go(f't0 {t} maxw',t=(t,79),tail='maxw')
    for i,a in enumerate('ABCD'): go('arm '+a,bars=(2*i,2*i+1),a8=11.02/4,ea=0); 
    for i,a in enumerate('ABCD'): go('arm '+a+' free c',bars=(2*i,2*i+1),a8=11.02/4,free_c=True,free_n=False)
    for e in((3.25,4),(4,5),(5,6),(6,7),(7,8),(8.5,13)): go(f'E {e} free c n4',E=e,free_c=True,free_n=False)
