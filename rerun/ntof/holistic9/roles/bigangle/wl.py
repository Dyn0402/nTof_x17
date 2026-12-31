import pandas as pd,numpy as np
d=pd.read_parquet('in.parquet'); d=d[d.good&d.tok].sort_values('mv2',ascending=False).drop_duplicates(['f','pid']); CAP=np.array([-12.2,-35.,-5.7])
def fr(z,i):
    a=z['arm'+i].to_numpy(); ax=np.isin(a,('A','C')); P=z[[f'p0_{x}{i}' for x in 'xyz']].to_numpy(float); D=z[[f'd_{x}{i}' for x in 'xyz']].to_numpy(float); n=np.where(ax,2,0); k=np.arange(len(z)); return P[k,2-n],D[k,2-n]/np.abs(D[k,n]),(P[k,2-n]-CAP[2-n])/np.abs(P[k,n]-CAP[n])
r=pd.read_parquet('rest.parquet'); r=r[~r.arm2.eq('B')].drop(columns=['g1','g2']).merge(d[['f','pid','g1','g2']],on=['f','pid']); LB={}
for a in 'ACD':
    t=d[(d.arm1==a)&d.g1.notna()]; u,s,st=fr(t,'1'); g=t.g1.to_numpy(int); best=None
    for L in range(0,260,10):
        w=u+L*s; o=np.argsort(w); med=[np.median(w[g==q]) for q in range(4)]; sg=np.sign(med[3]-med[0]); W=sg*w; b=[]; 
        for q in range(3): x=np.sort(W[(g==q)|(g==q+1)]); y=(g[np.argsort(W)]); c=np.linspace(np.median(W[g==q]),np.median(W[g==q+1]),60); b.append(c[np.argmin([((W>v)&(g==q)).sum()+((W<v)&(g==q+1)).sum() for v in c])])
        m=(np.digitize(W,b)==g).mean()
        if best is None or m>best[0]: best=(m,L,sg,b)
    m,L,sg,b=best; print(a,'trigger tracks',len(t),'best L',L,'group right %.3f'%m,'edges',np.round(b)); LB[a]=best
    # probability of the group given distance: smear width from the trigger tracks
    z=r[r.arm2==a].copy(); u,s,st=fr(z,'2'); g=z.g2.to_numpy(float); ok=np.isfinite(g); 
    for nm,k in (('place = slope (|diff|<.1)',np.abs(s-st)<.1),('diff .2-.4',(np.abs(s-st)>=.2)&(np.abs(s-st)<.4)),('diff > .4',np.abs(s-st)>=.4),('diff > .3 & place > .5',(np.abs(s-st)>=.3)&(np.abs(st)>.5)),('diff>.3 & place<.4',(np.abs(s-st)>=.3)&(np.abs(st)<.4))):
        q=k&ok; pm=np.digitize(sg*(u+L*s),b); pc=np.digitize(sg*(u+L*st),b); df=q&(pm!=pc); print('   ',nm,'n',q.sum(),'right: measured %.2f capsule %.2f'%((pm==g)[q].mean(),(pc==g)[q].mean()),'| where they differ n',df.sum(),'measured',(pm==g)[df].sum(),'capsule',(pc==g)[df].sum())
