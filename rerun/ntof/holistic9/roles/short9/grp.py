import numpy as np,uproot,glob
for f in sorted(glob.glob('sim/*_clu.root')):
    if 'fast' in f or 'Run Summary' not in open(f.replace('_clu.root','.log')).read(): continue
    a=uproot.open(f)['clu'].arrays(['arm','g','p'],library='np'); G=(a['g']>.3)&(a['g']<2); n=G.sum(0); arm=[(G.any(1)&(a['arm']==i)).sum() for i in range(4)]; b=(G.any(1)&(a['p'].max(1)>.5)).sum(); print(f[4:-9],'groups',(n/n.sum()).round(2),'(2+3)/(1+4) %.2f'%((n[1]+n[2])/(n[0]+n[3])),'arms DBAC',np.round(np.array(arm)/sum(arm),2),'with bar %.3f'%(b/n.sum()))
