"""un1.py -- single-arm triggers, live-time corrected rates per 1e12 p, split by track / no track, by plastic energy, wall group, bar, dt. -> un1.npz"""
import glob,numpy as np,pandas as pd
E=np.r_[1.2,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,25,28,32,36,40,45,50,55,60,65,70,74.]; nE=len(E)-1
L=pd.read_csv('livetime.csv'); lf={c:np.array([(g:=L[(L.cls==c)&(L.lo>=a-1e-6)&(L.hi<=b+1e-6)]).k_all.sum()/(g.rate_kHz*g.ms_total).sum() for a,b in zip(E[:-1],E[1:])]) for c in('par','ded')}
K={(0,0):38.55,(0,1):42.87,(2,0):71.22,(2,1):68.25,(3,0):45.64,(3,1):58.01,(1,0):50.,(1,1):50.}; WK=np.array([92.77,120.,129.62,124.64])
KM=np.array([[K[a,b] for b in range(2)] for a in range(4)]); B={}
def bump(k,j,w,x=None,n=1):
    h=np.bincount(j*n+(x if x is not None else 0),weights=w,minlength=nE*n)[:nE*n].reshape(nE,n); h2=np.bincount(j*n+(x if x is not None else 0),weights=w*w,minlength=nE*n)[:nE*n].reshape(nE,n); a,b=B.get(k,(0,0)); B[k]=(a+h,b+h2)
P=0
if __name__=='__main__':
    for f in sorted(glob.glob('mt/run_*.parquet')):
        r=f.split('/')[-1][:-8]
        if 'run_79_' in r or 'run_81_' in r: continue
        bs=pd.concat([pd.read_parquet(x).assign(ntof=int(x.split('_')[-2])) for x in glob.glob(f'../match/slimev/{r}_2*_bunches.parquet')]); bs=bs[(bs.has_beam>0)&(bs.intensity_e10>50)&(bs.fitted>0)]; P+=bs.intensity_e10.sum()*1e10
        d=pd.read_parquet(f); d=d.merge(bs[['ntof','bunch','intensity_e10']],on=['ntof','bunch']); j=np.digitize(d.t,E)-1; ok=(j>=0)&(j<nE); d=d[ok]; j=j[ok]; w=np.where(d.intensity_e10<600,1/lf['par'][j],1/lf['ded'][j]); F=d.fire.to_numpy().astype(int); T=d.trk.to_numpy().astype(int)
        bump(('all',),j,w); bump(('none',),j[F==0],w[F==0]); m=(F&(F-1))>0; bump(('pattern',),j,w,F,16); bump(('pattern_trk',),j[m],w[m],T[m]&F[m],16)
        for i,a in enumerate('ABCD'):
            m=F==(1<<i); q=d[m]; jj=j[m]; ww=w[m]; tk=((T[m]>>i)&1).astype(int); pb=q['pb_'+a].to_numpy().astype(int); wg=q['wg_'+a].to_numpy().astype(int); pe=q['pmv_'+a].to_numpy()/KM[i,pb]; we=q['wmv_'+a].to_numpy()/WK[i]
            for s in (0,1):
                z=tk==s; bump((a,s,'n'),jj[z],ww[z]); bump((a,s,'P'),jj[z],ww[z],np.clip((pe[z]*2).astype(int),0,39),40); bump((a,s,'W'),jj[z],ww[z],np.clip((we[z]*20).astype(int),0,59),60); bump((a,s,'g'),jj[z],ww[z],wg[z]*2+pb[z],8)
                bump((a,s,'dt'),jj[z],ww[z],np.clip(((q['tp_'+a].to_numpy()-q['tw_'+a].to_numpy())[z]+40).astype(int),0,79),80); bump((a,s,'ns'),jj[z],ww[z],np.clip(np.digitize(q['ns_'+a].to_numpy()[z],[0,1,3,5,8,12,20,50,200]),0,9),10)
            hi=pe>8.; 
            for s in (0,1): z=hi&(tk==s); bump((a,s,'hi'),jj[z],ww[z])
    np.savez('un1.npz',E=E,P=P,keys=np.array(['|'.join(map(str,k)) for k in B]),**{'|'.join(map(str,k)):np.stack(v) for k,v in B.items()}); print('protons',P)
