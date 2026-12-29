"""cand_nar.py -- as cand_bar for the three bars without compression (A1 A2 B2), with the resolution that role spec measures with tracks (about 10 % at 4 MeV): a = .20, b = .02 in all bars; element templates with the same resolution."""
import lib; lib.P['a']=.20; lib.P['b']=.02
import cand as K; from cand import *
def dep2(h):
    d=cnt(h,sm=False); s=np.sqrt(.04*D+(.02*D)**2); S2=np.exp(-.5*((D[None]-D[:,None])/s[:,None])**2)/s[:,None]/(2*np.pi)**.5*.1; c=np.r_[0,np.cumsum(d@S2)]; return np.diff(np.interp(E,np.arange(131)*.1,c))
T2={n:dep2(h) for n,h in HV.items()}; T2['cable Cl']=T2['Cl']
if __name__=='__main__':
  for lab,bb in {'A1A2B2':['A1','A2','B2'],'A2':['A2']}.items():
    ii=[BARS.index(b) for b in bb]; f=lambda b,m:(np.histogram(b[m,0],E,weights=b[m,2])[0],np.histogram(b[m,0],E,weights=b[m,2]**2*4)[0])
    for p in per3:
        x=loadmc(p); b=bars(x); b=b[np.isin(b[:,4],ii)]; q=b[:,3].astype(int); tm=(b[:,1]>T[0])&(b[:,1]<T[1]); k1=x['kind'][q]==1; Zq=x['Z'][q]; h=k1&(Zq==1); e=bars(loadmc(ES[p])); m=(e[:,1]>T[0])&(e[:,1]<T[1])&np.isin(e[:,4],ii); K.M[p]=(f(b,h&tm),f(b,~h&tm),f(e,m),f(b,k1&(Zq==13)&tm))
        for s in SC: K.DD[p,s]=[u.sum((0,1)) for u in cube(p,T,E,sc=s,bars_=bb)]
    al=sum(K.M[p][3][0] for p in per3); s0=al/al.sum()/(T2['Al']/T2['Al'].sum()); pf=np.polyfit(np.log(lE[:14]),np.log(s0[:14]),2); sf=np.exp(np.polyval(pf,np.log(lE))); sf[15:]=sf[14]
    print('=====',lab); R=[]
    for n in ['mix',None]+list(HV):
        for so in (0,1):
            if n in('mix',None) and so: continue
            t_=None if n is None else 'mix' if n=='mix' else T2[n]*(sf if so else 1); r={p:K.fit(p,[] if n is None else [K.M[p][1][0]] if n=='mix' else [t_]) for p in per3}; R.append((sum(r[p][0] for p in per3),n,so,r))
    for t,n,so,r in sorted(R,key=lambda u:u[0])[:22]: print('soft' if so else 'raw ',str(n).ljust(4),'%.0f'%t,' | '.join('%s %.0f sc %.2f edge %.1f H %.2f x %.0f'%(p,r[p][0],r[p][1],r[p][2],r[p][3][0],0 if n is None else r[p][3][1]*(K.M[p][1][0] if n=='mix' else T2[n]*(sf if so else 1))[HA].sum()) for p in per3))
    for p in per3: d,v=K.DD[p,1.]; h,n,g,_=K.M[p]; print(p,'data',d,'\n   G4',h[0]+n[0],'edge',g[0],'\n   data/(G4+edge)',d/(h[0]+n[0]+g[0]),'err',(np.sqrt(v+h[1]+n[1]+g[1])/(h[0]+n[0]+g[0]))[8:])
