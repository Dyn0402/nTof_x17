"""live2.py -- the table's method applied to exactly the bunches of livefrac.py, to separate method from sample; and the campaign table with the correction factor. -> live_corrected.csv"""
import os; exec(open('livefrac.py').read().split("E=np.r_[1.05")[0])
E=np.r_[1.05,1.2,1.5,np.arange(2,17,1.),18,20,22,25,28,32,36,40,45,50,55,60,65,70,74.]; n=len(E)-1; A={}
for f in sorted(glob.glob(TD+'cand/*.parquet')):
    nm=os.path.basename(f)[:-8]; run='_'.join(nm.split('_')[:2]); 
    if int(run[4:])<84: continue
    D=pd.read_parquet(H0+f'match/slimev/{nm}_events.parquet'); B=pd.read_parquet(TD+f'pulses/{nm}.bunches.parquet'); D['zero']=0; D=lt.addzero(D,nm); D=D[D.bunch.isin(B.bunch)].sort_values(['bunch','t_pred_ns'])
    C=pd.read_parquet(f); a=C.arm.to_numpy(); off=times(nm); g=C.g.to_numpy().astype(int); g=g-g.min(); i1=C.dt1.between(-22,26); i2=C.dt2.between(-22,26); C['x']=np.minimum(C.w/WTg[a,g],np.maximum(np.where(i1,C.p1/PTb[a,0],0),np.where(i2,C.p2/PTb[a,1],0))); C['k']=C.bunch*1e9+C.t-off[a]; S=C[C.x>=1.3].sort_values('k'); k=S.k.to_numpy(); k=k[np.r_[True,np.diff(k)>60]]
    for c,q in ((0,B[B.intensity_e10<600]),(1,B[B.intensity_e10>=600])):
        x=D[D.bunch.isin(q.bunch)]; t=np.maximum(x.t_pred_ns.to_numpy()/1e3,0); b=x.bunch.to_numpy().astype('i8'); aa,nx=lt.intervals(t,b,lt.nbuf(run)); ok=(nx>aa)&np.isfinite(nx); tn=nx[ok]/1e3; en=np.minimum(nx,75000.); K=b*1e9+t*1e3; kk=k[np.isin((k//1e9).astype(int),q.bunch)]; jj=np.clip(np.searchsorted(K,kk),1,len(K)-1); hit=np.minimum(abs(K[jj]-kk),abs(K[jj-1]-kk))<60; tk=(kk%1e9)/1e6
        for j in range(n):
            lo,hi=E[j],E[j+1]; lv=np.clip(np.minimum(en,hi*1e3)-np.maximum(aa,lo*1e3),0,None).sum()/1e3; v=np.array([lv,((tn>=lo)&(tn<hi)).sum(),((t/1e3>=lo)&(t/1e3<hi)).sum(),len(q)*(hi-lo),((tk>=lo)&(tk<hi)).sum(),(hit&(tk>=lo)&(tk<hi)).sum()]); A.setdefault((c,j),[]).append(v)
T=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/r4/cal/live_fraction.csv'); T=T[T.runs=='82-162']; O=[]; rng=np.random.default_rng(0)
for (c,j),v in sorted(A.items()):
    v=np.array(v); f=lambda s:((s[2]/s[3])/(s[1]/s[0]),s[5]/s[4]); s=v.sum(0); L,M=f(s); bt=np.array([np.divide(*f(v[rng.integers(0,len(v),len(v))].sum(0))[::-1]) for _ in range(200)]); tb=T[(T.cls==('ded' if c else 'par'))&(T.lo_ms<=(E[j]+E[j+1])/2)&(T.hi_ms>(E[j]+E[j+1])/2)].live_fraction.iloc[0]
    O.append(dict(cls='ded' if c else 'par',lo=E[j],hi=E[j+1],table=tb,table_same=L,match=M,ratio=M/L,err=np.nanstd(bt)))
O=pd.DataFrame(O); O['live_corrected']=O.table*O.ratio; O.to_csv('live_corrected.csv',index=False); print(O.round(4).to_string())
