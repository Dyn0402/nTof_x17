from lib import *
for k in acqs('run_161__stat090_dA500rA(540|560|530)'):
    for ai,a in enumerate(ARMS):
        out=[k[18:33],a,setting(k)[a]]
        for v,feu in zip('xy',FEU[a]):
            z=load(k,feu); F=flags(k,z); arm=sel(F); on=arm==ai; off=(arm>=0)&~on; c=clusters(z)
            if v=='x' and a=='A' : 
                e=np.isin(c.ev,np.where(on)[0])&(c.n>=4); print('tp0',np.bincount(c.tp0[e].clip(0),minlength=20),'tp1',np.bincount(c.tp1[e].clip(0),minlength=20)); e2=np.isin(c.ev,np.where(off)[0])&(c.n>=4); print('off tp0',np.bincount(c.tp0[e2].clip(0),minlength=20))
                print('n',np.bincount(c.n[e].clip(0,30)))
            r=[]
            for nm in (1,2,3,4,5,6):
                h=np.zeros(len(F),bool); h[c.ev[c.n>=nm]]=True; r.append(f'{h[on].mean():.2f}/{h[off].mean():.2f}')
            out+=[v,on.sum(),off.sum(),*r]
        print(*out)
