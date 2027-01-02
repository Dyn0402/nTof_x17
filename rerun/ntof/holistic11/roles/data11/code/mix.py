"""mix.py RUN -- overlay result: hydrogen-edge scale in single (S) and doubled (M) bunches, hard counts S, M, M3 (fit and height amplitude), pile-up share p = (M-2S)/2S, response J"""
import sys; from common import *; from gain2 import scan; import gain2
r=int(sys.argv[1]); z=np.load(f'r_{r}.npz'); MV=z['MV']; H={k:z['H_'+k] for k in('S','M','M3','J','J0')}; N={k:z['N_'+k] for k in('S','M','M3')}; TBr=z['TB']/1e3; k0=3                   # first bin of 10 us
W=[(0,2),(2,5),(5,8),(8,11),(11,14),(14,17),(17,19),(19,23)]
print(r,'bunches par/ded',N['S'][:,0],'pairs',N['M'][:,0],'triples',N['M3'][:,0])
def hard(h,b,lo=3.,hi=7.): c=np.r_[0,np.cumsum(h)]; e=[np.log(float(sc.plastic_mV(x,b,run=r))) for x in(lo,hi)]; return np.interp(e[1],np.log(MV),c)-np.interp(e[0],np.log(MV),c)
for am,nm in((1,'fit'),(0,'height')):
    for c in(0,1):
        print('amplitude:',nm,'class',c)
        for a,b_ in W:
            g={}; cnt={}
            for k in('S','M','M3'):
                gg=[]; 
                for i,b in enumerate(BAR): ref=H['S'][am,c,i,k0+19:k0+23].sum(0); x=scan(H[k][am,c,i,k0+a:k0+b_].sum(0),ref,MV,b,r); gg.append(x[:2])
                gg=np.array(gg); w=1/gg[:,1]**2; ok=np.isfinite(gg[:,0]); g[k]=((gg[ok,0]*w[ok]).sum()/w[ok].sum(),1/w[ok].sum()**.5) if ok.any() else (np.nan,0); cnt[k]=sum(hard(H[k][am,c,i,k0+a:k0+b_].sum(0),b) for i,b in enumerate(BAR))
            s,m,m3=[cnt[k]/max(N[k][c,0],1) for k in('S','M','M3')]; es,em=cnt['S']**.5/max(N['S'][c,0],1),cnt['M']**.5/max(N['M'][c,0],1); J=sum(hard((H['J']-H['S'])[am,c,i,k0+a:k0+b_].sum(0),b) for i,b in enumerate(BAR)); J0=sum(hard(H['J0'][am,c,i,k0+a:k0+b_].sum(0),b) for i,b in enumerate(BAR))
            rate=H['S'][0,c,:,k0+a:k0+b_].sum()/max(N['S'][c,0],1)/8/(TB[b_]-TB[a]); print('%5.0f-%5.0f us rate %.2f/us'%(TB[a],TB[b_],rate),'edge S %.3f M %.3f M3 %.3f +-%.3f'%(g['S'][0],g['M'][0],g['M3'][0],g['M'][1]),'| S %.1f M %.1f M3 %.1f'%(s,m,m3),'| pile-up share from M %.3f +- %.3f, from M3 %.3f'%((m-2*s)/2/s,np.hypot(2*es,em)/2/s*.8,(m3-3*s)/6/s),'| response %.3f'%(J/max(J0,1)))
