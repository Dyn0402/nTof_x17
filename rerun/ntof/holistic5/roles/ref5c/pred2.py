"""pred2.py -- expectation from my own plain sample alone and from both samples together -> pred_ion.csv, pred_comb.csv"""
import pred as P; from pred import *
_s=P.spec; P.spec=lambda T:np.where(T<3.5,0,_s(np.maximum(T,3.5)))
N=data(); S,w=load(); I=pd.read_parquet('ion.parquet'); I['f']+=50; wi=I.w0.to_numpy(); pd.set_option('display.width',220); K=['std_reg_in','std_abv_in','height_reg_in','height_abv_in','doca_reg_in','doca_abv_in','std_reg_out','height_abv_out','doca_abv_out','tail']
for nm,Z,W in (('ion',I,wi),('comb',pd.concat([S,I],ignore_index=True),np.r_[.7*w,.3*wi])):
    T,_,_=table(Z,W,N,ns=10); T['z']=(T.seen-T.exp)/np.sqrt(T.exp+T.sim**2+T.sb**2); T.to_csv(f'pred_{nm}.csv',index=False); print(nm); print(T[T.cls.isin(K)].pivot(index='cls',columns='t',values=['seen','exp','sim','sb','z']).round(1).to_string())
