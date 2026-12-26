"""samecheck.py <arm> -- the same true pairs (s > 30 mm), same overlay triggers and same seeds, digitised by last round's program (x-y offset -18.8 ns) and by main 7e2586e4: found with f < .85, paired comparison"""
import sys,glob,json,numpy as np,pandas as pd; a=sys.argv[1]; D='/media/ucla/work/ntof_pass2/holistic/digi/'
src=open('ana3.py').read(); src=src[:src.index("for a in 'AC':")]; exec(src)
def keep(cands,st):
    k=st.key.to_numpy(); sv=st[['trackID','u','v','w']].to_numpy(); R={}
    for q in cands.itertuples():
        i,j=np.searchsorted(k,[q.key,q.key+1]); z=sv[i:j]; ids=np.unique(z[:,0]); L=[]
        for X,Y in tr(q.cand):
            if not ok(X,Y): continue
            rx=abs(199.4-X['p0']+X['tan_theta']*(z[:,3]-35.1)-z[:,1]); ry=abs(Y['p0']-199.4-Y['tan_theta']*(z[:,3]-35.1)-z[:,2])
            if min(np.quantile(rx[z[:,0]==t],.3) for t in ids)<8 and min(np.quantile(ry[z[:,0]==t],.3) for t in ids)<8: L.append(min(f3(X['q_profile']),f3(Y['q_profile'])))
        R[q.key]=(len(L)==2 and max(L)<.85,len(L)>=1)
    return pd.DataFrame(R,index=['keep','one']).T.astype(bool)
st=pd.read_parquet(f'dig2/steps_{a}.parquet').sort_values(['key','trackID','time']); n=pd.concat([pd.read_parquet(f) for f in glob.glob(f'dig2/out/{a}_*.parquet')]); o=pd.concat([pd.read_parquet(f) for f in glob.glob(D+f'out/{a}_*.parquet')]); o=o[o.key.isin(n.key)]; m=n.merge(o,on='key',suffixes=('_n','_o')); print(a,'pairs',len(m),'same overlay trigger',(m.ov_n==m.ov_o).mean()); N,O=keep(n,st),keep(o,st); b=N.join(O,lsuffix='_n',rsuffix='_o'); t=pd.crosstab(b.keep_o,b.keep_n); print(t); l,g=t.loc[True,False],t.loc[False,True]; print('new/old %.3f +- %.3f'%(b.keep_n.mean()/b.keep_o.mean(),np.sqrt(l+g)/b.keep_o.sum()),'one track found new %.3f old %.3f'%(b.one_n.mean(),b.one_o.mean()))
