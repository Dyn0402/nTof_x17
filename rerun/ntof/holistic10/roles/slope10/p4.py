from p3 import *
g=pd.read_parquet('g4s.parquet'); g=g[(g.c1.abs()<20)&(g.h1.abs()<60)&g.arm2.isin(list('ACD'))].copy(); G=g.copy()
K=lambda q:(q.cl2.abs()<.45)&(q.ch2.abs()<.45); OF=dict(A=(1,-20.),C=(-1,-26.),D=(-1,-14.))
def E_(q,W,of,nb=300):
    if len(q)<8: return (np.nan,)*3
    sg=q.arm2.map(lambda a:of[a][0]).to_numpy(float); o=q.arm2.map(lambda a:of[a][1]).to_numpy(float); um=sg*(q.ul2+L*q.tl2)-o; uc=sg*(q.ul2+L*q.cl2)-o; c=-175+100*q.g2.to_numpy(float); d=(uc-um).to_numpy(); r=(c-um).to_numpy(); k=np.abs(um)<200; d,r,W=d[k],r[k],np.asarray(W,float)[k]; f=lambda i:(W[i]*r[i]*d[i]).sum()/(W[i]*d[i]**2).sum(); i=np.arange(len(d)); rg=np.random.default_rng(1); return f(i),np.std([f(rg.integers(0,len(d),len(d))) for _ in range(nb)]),k.sum()
rg=np.random.default_rng(8); b=g[K(g)].copy(); b['tl2']=rg.uniform(-.5,.5,len(b)); b['th2']=rg.uniform(-.5,.5,len(b)); b['ru2']=b.tl2-b.cl2; b['rh2']=b.th2-b.ch2
g=g[K(g)]; q=s[s.g2.notna()]; f=lambda x:x[['ru2','rh2']].abs().max(axis=1)>.2
if __name__=='__main__':
    for of in (OF,{a:(v[0],v[1]+15) for a,v in OF.items()}):
        print('Geant4 offsets',of)
        for nm,k in (('off',f),('side>.2',lambda x:x.ru2.abs()>.2),('side>.3',lambda x:x.ru2.abs()>.3),('side<.2',lambda x:x.ru2.abs()<.2)):
            for a in ('ACD','A','C','D'):
                z=lambda x:x[k(x)&x.arm2.isin(list(a))]; A,B_,d=z(g),z(b),z(q); ea,eb,ed=E_(A,A.w,of),E_(B_,B_.w,of),E_(d,np.ones(len(d)),O_); x=(ed[0]-ea[0])/(eb[0]-ea[0]); print('  %-8s %-4s Geant4 as it is %.2f+-%.2f | random slope %.2f+-%.2f | data %.2f+-%.2f (%d) -> share of wrong slopes %.2f +- %.2f'%(nm,a,*ea[:2],*eb[:2],*ed,x,ed[1]/abs(eb[0]-ea[0])))
    # absolute: rate of off tracks data / Geant4 normalised to good tracks
    for a in 'ACD':
        A=g[g.arm2==a]; d=q[q.arm2==a]; h=lambda x,w:np.histogram(x[['ru2','rh2']].abs().max(axis=1),[0,.1,.2,.3,.4,1],weights=w)[0]; hd,hg=h(d,None),h(A,A.w); print(a,'max residual 0,.1,.2,.3,.4: data',hd,'Geant4 scaled to <.2',(hg*hd[:2].sum()/hg[:2].sum()).round(1),'true-slope off share of measured off %.2f'%(A.w[(A.true_tl2-A.cl2).abs().gt(.15)|(A.true_th2-A.ch2).abs().gt(.15)][f(A)].sum()/A.w[f(A)].sum()))
