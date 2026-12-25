"""combo.py -- all production triggers without DREAM: own pairs (trg/) + role calo's reductions (calo/trg3), unique (run,bunch), same hardware edges -> combo.npz: T(run,b,t,arm,p/edge), S accidentals, bunch list"""
from lib import *; import pandas as pd
def own(rmin=224523):
    O=[];X=[];BB=[]
    for f in sorted(glob.glob(D+'trg/*.npz')):
        r=int(os.path.basename(f)[:-4]); z=np.load(f)
        if r<rmin or not z['on'] or z['tmax']<78: continue
        for n,l in(('T',O),('S',X)): t=z[n]; l.append(pd.DataFrame(dict(run=r,bunch=t['b'],t=t['t'],arm=t['a'],pe=t['p']/PT[t['a'].astype(int)])))
        BB.append(pd.DataFrame(dict(run=r,bunch=z['b'],q=z['q'])))
    return pd.concat(O),pd.concat(X),pd.concat(BB)
def load():
    T,S,B=own(); have=set(zip(B.run,B.bunch)); O=[T];X=[S];BB=[B]
    for f in sorted(glob.glob(D+'../calo/trg3/*_224???.parquet')):
        r=int(f[-14:-8]); b=pd.read_parquet(f.replace('.parquet','_b.parquet')); b['run']=r; b=b[(b.q>.7e12)&np.array([(r,x) not in have for x in b.bunch])]; have|=set(zip(b.run,b.bunch)); d=pd.read_parquet(f); d=d[d.bunch.isin(b.bunch)]; g=d[['g0','g1','g2','g3']].to_numpy().max(1); a=d.arm.values; pe=np.maximum(d.p1,d.p2).values/PT[a]; k=(g>=WT[a])&(pe>=1); d=d[k]; d=pd.DataFrame(dict(run=r,bunch=d.bunch.values,t=d.t.values,arm=d.arm.values,pe=pe[k],ctl=d.ctl.values)); O.append(d[d.ctl==0].drop(columns='ctl')); X.append(d[d.ctl==1].drop(columns='ctl')); BB.append(pd.DataFrame(dict(run=r,bunch=b.bunch.values,q=b.q.values/7e12)))
    return pd.concat(O,ignore_index=True),pd.concat(X,ignore_index=True),pd.concat(BB,ignore_index=True)
if __name__=='__main__':
    T,S,B=load(); print(len(B),'bunches',B.run.nunique(),'runs Q',B.q.sum()); a,_,b=own(); r2=set(T.run)-set(a.run)
    for n,rs in(('own',set(a.run)),('calo',r2)):
        t=T[T.run.isin(rs)]; s=S[S.run.isin(rs)]; Q=B[B.run.isin(rs)].q.sum(); print(n,Q,(np.histogram(t.t,[1,2,4,8,12,18,25,40,60,79])[0]/Q).round(2),(np.histogram(s.t,[1,2,4,8,12,18,25,40,60,79])[0]/Q).round(2))
