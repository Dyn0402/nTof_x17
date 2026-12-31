from lib import *
print('windows ok',OK.sum())
def show(lab,s,names,kind,G):
    for nm,y in(('walls .5-1.2',Yw(.5,1.2)),('walls .3-2',Yw(.3,2)),('bars 1-3',Yb(1,3))):
        X=np.stack([idx(HL[a] if isinstance(a,str) else a,kind) for a in names],1)[s]; p,e,d,m=fit(y[s],X,G[s] if G is not None else None); print(f'{lab:28s} {nm:13s} n={s.sum()} dev={d:.0f} '+' '.join(f'{a}:{x:.0f}+-{ee:.0f}' for a,x,ee in zip(names,p,e)),flush=True)
N=('Li',8.8,'Al','m18','Mn')
for kind in('daq','log'):
  for sl,s in(('noRND',OK&~RND),('all',OK)):
    for G,gl in((None,'1c'),(run,'per run')): show(f'{kind} {sl} {gl}',s,N,kind,G)
big=np.array([ (run==r).sum()>=40 for r in np.unique(run)]); big=np.isin(run,np.unique(run)[big])
for lab,s in(('log runs>=40 win',OK&big),('log RND only',OK&RND),('log ordinary beam runs',OK&~RND&big&(last<40)),('log ordinary, last<40',OK&~RND&(last<40))):
    show(lab+' 1c',s,N[:3],'log',None); show(lab+' per run',s,N[:3],'log',run)
