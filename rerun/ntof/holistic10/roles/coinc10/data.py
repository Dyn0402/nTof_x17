"""data.py <run> -- partner pulses per tag (3-7 MeV, one bar) in the other arms, signal window +-WIN around the measured offset, accidentals from 70-310 ns on both sides (/16). Time windows of the tag; by relation neighbour / opposite; by even / odd bunch and dedicated / parasitic.
-> data_<run>.npz  A[win, half, bar, rel, NK, (on, off)], N[win, half, bar], Q"""
import sys; from coin import *
r=int(sys.argv[1]); TW=[(1.01,3.),(3.,6.),(6.,11.),(11.,20.),(40.,79.)]; NP=len(EB)-1; NK=NP+len(WB)-1; pl,wa,li,Q=load(r); z=np.load(B+f'w_{r}.npz'); bi=dict(z['bunches']); o=np.load(f'off_{r}.npz'); off,ow=o['off'],o['ow']; W=WIN; OF=(310-70)*2/(2*W)
A=np.zeros((len(TW),2,8,2,NK,2)); N=np.zeros((len(TW),2,8)); D=np.zeros((2,2)); DT={}
ded={int(b):q>5.5e12 for b,q in bi.items()}; J={}
for i in range(8):
    k,t,E=pl[i]; m=(E>3)&(E<7); k,t=k[m],t[m]; bn=(k//1e9).astype(int); hf=bn%2; w=np.full(len(t),-1)
    for a,(x,y) in enumerate(TW): w[(t>=x)&(t<y)]=a
    ok=w>=0; k,t,hf,w,bn=k[ok],t[ok],hf[ok],w[ok],bn[ok]; np.add.at(N,(w,hf,i),1); dd=np.array([ded.get(b,False) for b in bn]).astype(int) if len(bn) else np.zeros(0,int); D[:,0]+=np.bincount(dd[w<4],minlength=2)
    for src,L,ofs,BN,s0 in((pl,range(8),off,EB,0),(wa,sorted(wa),ow,WB,NP)):
        for j in L:
            aj=j//2 if s0==0 else j//4
            if aj==i//2: continue
            k2,_,e2=src[j]; rel=int(OPP[i//2]==aj); c=ofs[i,j]; p,q=near(k2,k,c-310,c+310); d=k2[q]-k[p]-c; b=np.digitize(e2[q],BN)-1; g=(b>=0)&(b<len(BN)-1); p,d,b=p[g],d[g],b[g]; on=np.abs(d)<W; of=np.abs(d)>70
            np.add.at(A[...,0],(w[p[on]],hf[p[on]],i,rel,b[on]+s0),1); np.add.at(A[...,1],(w[p[of]],hf[p[of]],i,rel,b[of]+s0),1/OF); e=BN[b]>=(.8 if s0==0 else .3); u=w[p]<4; D[:,1]+=np.bincount(dd[p[on&e&u]],minlength=2)-np.bincount(dd[p[of&e&u]],minlength=2)/OF
            for nm,late in(('early',w[p]<4),('late',w[p]==4)): J[('P' if s0==0 else 'W')+nm]=J.get(('P' if s0==0 else 'W')+nm,0)+np.histogram(d[late&e],np.arange(-60,61,3))[0]
np.savez(f'data_{r}'+('' if W==9 else f'_{W:g}')+'.npz',A=A,N=N,Q=Q,D=D,**{'dt_'+k:v for k,v in J.items()}); S=A.sum((1,2)); n=N.sum((1,2)); print('run',r,'pulses',round(Q,1),'tags per 7e12 and window',(n/Q).round(1)); 
for nm,sl in(('plastic > .5',slice(1,NP)),('plastic > .8',slice(2,NP)),('wall > .3',slice(NP+1,NK)),('wall > .5',slice(NP+2,NK))):
    for rl,nr in((0,'neighbour'),(1,'opposite')): x=S[:,rl,sl].sum(1); print(f'{nm:14s}{nr:10s}',' '.join('%.2f+-%.2f (acc %.2f)'%(100*(a-b)/c,100*(a+b/OF)**.5/c,100*b/c) for (a,b),c in zip(x,n)))
print('dedicated / parasitic partner share %',(100*D[:,1]/np.maximum(D[:,0],1)).round(2)[::-1],'tags',D[::-1,0]); print({k:v.tolist() for k,v in J.items()})
