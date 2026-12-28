"""Bootstrap of pose clicks (screws +-, f prior 1.2 %, k +-0.02) and edges; volumes, mass."""
import numpy as np,json,pose,prof,re
kn=np.r_[1.5,np.arange(5,96,5.)]; D0=dict(pose.CL['A']),dict(pose.CL['B'])
al=[(0,3.8,1),(3.8,7.21,3),(7.21,8.022,1.5),(8.022,8.834,1.5),(8.834,9.375,1),(9.375,9.988,3),(9.988,10.6,3),(10.6,10.6,42),(10.6,9.988,3),(9.988,9.375,3),(9.375,8.833,1),(8.833,7.206,3),(7.206,6.582,1),(6.582,4.708,3),(4.708,4.436,1),(4.436,3.621,3),(3.621,3.611,1),(3.611,3.503,10.7),(3.5,3.5,.3)]
cf=[(0,2.226,.9),(2.226,4.7,1),(4.7,8.11,3),(8.11,10.275,4),(10.275,11.5,6),(11.5,11.5,42),(11.5,10.275,6),(10.275,8.106,4),(8.106,5.608,4),(5.608,4.521,4),(4.521,4.4,12)]
V=lambda c: sum(np.pi*h/3*(a*a+a*b+b*b) for a,b,h in c)/1e3
Va,Vc=V(al),V(cf); print('drawn: liner outside %.2f cm3 (length %.1f), wrap outside %.2f cm3 (length %.1f), wrap volume %.2f cm3, density from 6.5-6.77 g: %.2f-%.2f'%(Va,sum(c[2] for c in al),Vc,sum(c[2] for c in cf),Vc-Va,6.5/(Vc-Va),6.77/(Vc-Va)))
Vo=np.pi*sum(np.interp(np.arange(0,86.9,.1),np.r_[0,np.cumsum([c[2] for c in cf])],np.r_[0,[c[1] for c in cf]])**2)*.1/1e3
Ed={n:prof.edges(n) for n in 'AB'}
def one(rng=None):
    k=0
    if rng is not None:
        k=rng.normal(0,.015)
        for n,d in zip('AB',D0): 
            ks=list(d); pose.CL[n]={q:(d[q][0]+rng.normal(0,2),d[q][1]+rng.normal(0,2)) for q in ks if rng.random()>.15}
        P,f,_,_=pose.solve(rng.normal(3145,35) ,k)
    else: P,f,_,_=pose.solve()
    E=Ed if rng is None else {n:np.column_stack([e[:,0],e[:,1]+np.where(e[:,0]==0,-1,1)*b,e[:,2:]]) for n,e in Ed.items() for b in [rng.normal(0,.5)]}
    x,r,s,D,t,L,S,u=prof.fit(P,f,E,kn,k=k); return x,np.sqrt((r**2).mean())
def ana(x):
    R=x[6:]; Lc=x[5]; z=np.arange(0,Lc,.1); kk=np.r_[0,kn,Lc]; RR=np.interp(z,kk,np.r_[0,R,1.6]); od=lambda a,b: 2*RR[(z>=a)&(z<b)].mean()
    return dict(L=Lc,nose5=2*np.interp(5,kk,np.r_[0,R,1.6]),nose10=2*np.interp(10,kk,np.r_[0,R,1.6]),belly=od(17,23),waist=od(30,46),shoulder=od(53,63),barrel=od(17,62),neck=od(79,92),V=np.pi*(RR**2).sum()*.1/1e3,V_nose=np.pi*(RR[z<20]**2).sum()*.1/1e3,V_barrel=np.pi*(RR[(z>=20)&(z<60)]**2).sum()*.1/1e3,V_top=np.pi*(RR[z>=60]**2).sum()*.1/1e3)
if __name__=='__main__':
    b,_=one(); B=ana(b); rng=np.random.default_rng(1); S=[]
    for i in range(40):
        x,r=one(rng)
        if 90<x[5]<104 and r<6: S.append(ana(x))
    print('boot',len(S)); [print('%-9s %.2f  boot mean %.2f sd %.2f'%(q,B[q],np.mean([s[q] for s in S]),np.std([s[q] for s in S]))) for q in B]
    tube=.05; w=np.array([s['V'] for s in S])-Va-tube; print('wrap volume %.2f +- %.2f, times drawn %.2f, mass at 1.5/1.6 g/cm3 %.1f %.1f'%(B['V']-Va-tube,w.std(),(B['V']-Va-tube)/(Vc-Va),1.5*(B['V']-Va-tube),1.6*(B['V']-Va-tube)))
    np.savez('vol.npz',x=b,kn=kn); json.dump(B,open('vol.json','w'),default=float)
