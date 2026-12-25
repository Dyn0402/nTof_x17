"""xdig.py A|C NPROC [p1] -- digitise and reconstruct (pass-2 chain, digi's overlay triggers) every arm of xsteps_{p1} -> xrec_{arm}_{p}.parquet, and print the point-like second tracks found per 1e5 tracked events"""
import sys; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/digi']; from dgc import *; import pickle; from concurrent.futures import ProcessPoolExecutor
Q='/media/ucla/work/ntof_pass2/holistic/close/'; sys.path.insert(0,Q); from blob import f3
arm,J=sys.argv[1],int(sys.argv[2]); m=sys.argv[3] if len(sys.argv)>3 else 'p1'; ARMS={'A':(1,2,3),'C':(1,3)}[arm]     # arms whose simulated gap is at least that of the chamber
def main():
    x=pd.read_parquet(Q+f'xsteps_{m}.parquet'); x=x[x.armID.isin(ARMS)&(x.w>=35.1-GAP[arm])]; X=pd.read_csv(Q+f'xsel_{m}.csv'); X=X[X.armID.isin(ARMS)&(X.w>=35.1-GAP[arm])]; n=np.loadtxt(Q+f'xn_{m}.txt')[list(ARMS)].sum(); Z=pickle.load(open(O+f'overlay_{arm}.pkl','rb')); ev,st=Z['events'],Z['state']; pin,res,v=pins(arm); xy=1/(1+YX[arm]); js=[]
    for i,(k,g) in enumerate(x.groupby(['file','eventID','armID'])):
        rng=np.random.default_rng([77,i]); o=ev[rng.integers(len(ev))]; js.append(dict(eid=int(o['eid']),steps=g[['u','v','w','edep','time']].sort_values('time').reset_index(drop=True),ov=o,t0=pin[int(o['ftst_x'])]+float(rng.choice(res)),adc_per_e=ADC[arm],xy_split=xy,v_true=v,seed=int(rng.integers(1<<31)),truth=dict(file=k[0],eventID=int(k[1]),armID=int(k[2]))))
    install(arm)
    with ProcessPoolExecutor(J,initializer=init,initargs=(SIMB[arm],st,arm)) as ex: r=pd.DataFrame(ex.map(DG.run_one,js,chunksize=4))
    r=r[['file','eventID','armID','cand']]; r.to_parquet(Q+f'xrec_{arm}_{m}.parquet',index=False); ana(arm,m,r,X,n)
def ana(arm,m,r,X,n):
    c=X[(X.e>1500)&(X.r>5)]; g=dict(list(c.groupby(['file','eventID','armID']))); R=[]
    for q in r.itertuples():
        G=good(q.cand); z=g.get((q.file,q.eventID,q.armID))
        if z is None: continue
        for y in z.itertuples():
            b=[(min(f3(t[0]['q_profile'])[0],f3(t[1]['q_profile'])[0]),t[0]['q_sum']+t[1]['q_sum']) for t in G if abs(199.29-t[0]['p0']-y.u)<4+20*abs(t[0]['tan_theta']) and abs(t[1]['p0']-199.29-y.v)<4+20*abs(t[1]['tan_theta'])]; R.append(dict(e=y.e/1e3,r=y.r,dx=y.dx,dy=y.dy,w=y.w,ngood=len(G),found=len(b)>0 and len(G)>=2,f=max(b)[0] if b else np.nan,q=max(b)[1] if b else np.nan))
    R=pd.DataFrame(R); R.to_csv(Q+f'xfound_{arm}_{m}.csv',index=False); F=R[R.found]; print(arm,m,'tracked',n,'conversions',len(R),'found as a second good track',len(F),'per 1e5 %.1f +- %.1f'%(len(F)/n*1e5,len(F)**.5/n*1e5),'with f>=.85: %.1f +- %.1f'%((F.f>=.85).sum()/n*1e5,(F.f>=.85).sum()**.5/n*1e5)); R['s']=np.maximum(abs(R.dx),abs(R.dy)); print(R.assign(cl=pd.cut(R.e,[1.5,4,7,12,50]),sb=pd.cut(R.s,[0,12,24,40,80,120,400])).pivot_table(index='cl',columns='sb',values='found',aggfunc=['mean','size'],observed=False).round(2).to_string())
if __name__=='__main__': main()
