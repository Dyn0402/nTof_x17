"""cube.py -- ev/<run>.npz -> cube.npz : H[run,arm,bar,E,t,ctl,class] of emulated triggers in beam windows (class 0 parasitic q<6e12, 1 dedicated), per run charge/bunches, activity indices of earlier pulses;
beam-off O[run,arm,bar,E] with live time; windows without protons per window (zero.parquet)."""
import numpy as np,glob,pandas as pd,sys,os
from ev import E_of,mV_of
EE=np.array([3.3,3.8,4.5,5.5,6.5,7.,7.5,8.,8.5,9.,10,11,12,13,16,99.]); TE=np.round(np.arange(3,79.51,.5),2); BAD={224622,224627,224651,224658,224706}
TAU=dict(li8=1.2100,he6=1.1642,n16=10.286,f20=15.879,be11=19.85,al28=194.33)
if __name__=='__main__':
    G=pd.read_csv('gainoff.csv').g.to_numpy() if os.path.exists('gainoff.csv') else np.ones(8); O1=[]
    R=[];HH=[];OO=[];OR=[];ZZ=[]
    for f in sorted(glob.glob('ev/*.npz')):
        r=int(f[3:9]); z=np.load(f); q=z['q']/7e12
        if 'T' in z.files:
            T=z['T']; o=np.argsort(z['pkb']); pb,pt,pq=z['pkb'][o],z['pkt'][o]/1e9,z['pkq'][o]/7e12; good=pt>1e6; bn=z['bn']; m=dict(zip(pb,zip(pt,good)))
            lt=pt[good&(pq>.05)]; lq=pq[good&(pq>.05)]; s=np.argsort(lt); lt,lq=lt[s],lq[s]; t=np.array([m.get(b,(0,False))[0] for b in bn]); ok=t>1e6; idx={k:np.full(len(bn),np.nan) for k in TAU}; gap=np.full(len(bn),np.nan); t0=lt.min() if len(lt) else 0
            for i in np.flatnonzero(ok):
                j=np.searchsorted(lt,t[i]-.3); d=t[i]-lt[max(0,j-3000):j]
                if j: gap[i]=d[-1]
                for k,v in TAU.items(): idx[k][i]=(lq[max(0,j-3000):j]*np.exp(-d/v)).sum()
            bm=q>.1; cl=np.searchsorted(bn,T['b']); c=(q[cl]>.86).astype(int); k=bm[cl]; T=T[k]; c=c[k]
            HH.append(np.histogramdd(np.stack([T['a']*2+T['bar'],T['E'],T['t'],T['ctl'],c],1),[np.arange(9)-.5,EE,TE,[-.5,.5,1.5],[-.5,.5,1.5]])[0].astype('f4'))
            d=dict(run=r,nb0=(bm&(q<=.86)).sum(),nb1=(bm&(q>.86)).sum(),q0=q[bm&(q<=.86)].sum(),q1=q[q>.86].sum(),psok=ok.mean()); d.update({'i_'+k:np.nanmean(v[bm]) if ok.any() else np.nan for k,v in idx.items()}); R.append(d)
            if len(z['ZB']):
                Z=z['Z'] if 'Z' in z.files else np.zeros(0,[('b','i4'),('E','f4')])
                for b in z['ZB']:
                    i=np.searchsorted(bn,b); e=np.histogram(Z['E'][Z['b']==b],EE)[0]; ZZ.append(dict(run=r,b=b,t=t[i]-t0,gap=gap[i],**{'i_'+k:v[i] for k,v in idx.items()},**{f'e{j}':e[j] for j in range(len(e))}))
            # beam windows, late counts per bunch for the activity regression
            ns={}
            for nm,(e0,e1) in dict(L=(3.3,7.5),H=(8.5,13.)).items():
                y=T[(T['ctl']==0)&(T['E']>=e0)&(T['E']<e1)]; ns['n'+nm]=np.histogram2d(np.searchsorted(bn,y['b']),y['t'],[np.arange(len(bn)+1)-.5,[20,30,45,60,79]])[0].astype('i4')[bm]
            np.savez_compressed(f'ev/late_{r}.npz'.replace('ev/','late/'),**ns,q=q[bm],gap=gap[bm],LC=z['LC'][bm],t=(t-t0)[bm],**{k:v[bm] for k,v in idx.items()})
        elif r not in BAD and 'Z' in z.files and r>=224608:
            Z=z['Z']; n=np.bincount(np.searchsorted(z['bn'],Z['b']),minlength=len(z['bn'])); okb=n<=12; Z=Z[okb[np.searchsorted(z['bn'],Z['b'])]]; i=Z['a'].astype(int)*2+Z['bar']; h2=lambda g:np.histogram2d(i,E_of(i//2,i%2,mV_of(i//2,i%2,Z['E'].astype(float))*g[i]),[np.arange(9)-.5,EE])[0]; O1.append(np.stack([h2(np.ones(8)),h2(G-pd.read_csv('gainoff.csv').eg.to_numpy()),h2(G+pd.read_csv('gainoff.csv').eg.to_numpy())])); OO.append(h2(G)); OR.append((r,okb.sum(),(~okb).sum()))
    R=pd.DataFrame(R); np.savez('cube.npz',H=np.array(HH),O=np.array(OO),O1=np.array(O1),OR=np.array(OR),EE=EE,TE=TE); R.to_csv('runs.csv',index=False); pd.DataFrame(ZZ).to_parquet('zero.parquet'); print(R.round(2).to_string()); print(np.array(OR).T); print('cosmics Hz',(np.array(OO).sum((0,1))/np.array(OR)[:,1].sum()/.08).round(3)); print(np.array(OO).sum((1,2))/np.array(OR)[:,1]/.08)
