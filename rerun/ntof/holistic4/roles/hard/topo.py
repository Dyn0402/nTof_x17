"""topo.py -- chlorine cascades from the bars' tape, the wall bars, the chamber frames, the capsule: P(wall | 3-8 MeV, six bars), bar-bar share (same arm, other arm, > .8 MeV, 3-7 MeV), hard per 1000 captures, soft/hard -> topo.csv"""
from lib import *; WL=pd.read_csv(ll.H+'tables/wall.csv').set_index('grp'); six=['A1','A2','B2','C1','C2','D1']; AW=dict(A=29.,B=37.,C=40.,D=40.); rng=np.random.default_rng(4); R=[]
for t,n in (('f_world',1.2e6),('f_post',5e5),('c_world',7e5),('c_bar',5e5),('c_wall',5e5),('c_cham',5e5),('c_cap',3e5)):
    f=f'sim/{t}_singles.csv'
    if not os.path.exists(f): continue
    d=pd.read_csv(f,names='e a k c E'.split()); u,ie=np.unique(d.e.values,return_inverse=True); p=np.zeros((len(u),4,2)); g=np.zeros((len(u),4,4)); m=(d.k=='p').values; p[ie[m],d.a.values[m],d.c.values[m]]=d.E.values[m]; m=~m; g[ie[m],d.a.values[m],d.c.values[m]]=d.E.values[m]; c=defaultdict(float); NR=4
    for r in range(NR):
        e=np.zeros_like(p); w=np.zeros((len(u),4),bool)
        for a,A in enumerate('DBAC'):
            for i in(0,1): b=f'{A}{i+1}'; q=p[:,a,i]>1e-3; e[q,a,i]=smear(p[q,a,i],rng.normal(size=q.sum()),P.a[b],P.b[b])
            for i in range(4): q=g[:,a,i]>1e-3; gr=f'{A}{i+1}'; w[q,a]|=smear(g[q,a,i],rng.normal(size=q.sum()),WL.a[gr],WL.b[gr])*WL.k[gr]>AW[A]
        for a,A in enumerate('DBAC'):
            o=(np.delete(e,a,1).max((1,2))>.8)
            for i in(0,1):
                E=e[:,a,i]; h=(E>3)&(E<7); c['hard']+=h.sum(); c['soft']+=((E>1)&(E<1.75)).sum(); c['same']+=(h&(e[:,a,1-i]>.8)).sum(); c['oth']+=(h&o).sum()
                if f'{A}{i+1}' in six: s=(E>3)&(E<8); c['s6']+=s.sum(); c['p6']+=(s&w[:,a]).sum()
    er=lambda a,b:np.sqrt(c[a]/c[b]*(1-c[a]/c[b])/(c[b]/NR)); R.append(dict(src=t,hard_per1e3=1000*c['hard']/NR/n,soft_hard=c['soft']/c['hard'],P=c['p6']/c['s6'],eP=er('p6','s6'),same=c['same']/c['hard'],esame=er('same','hard'),other=c['oth']/c['hard'],eother=er('oth','hard')))
R=pd.DataFrame(R); R.to_csv('topo.csv',index=False); print(R.round(4).to_string())
