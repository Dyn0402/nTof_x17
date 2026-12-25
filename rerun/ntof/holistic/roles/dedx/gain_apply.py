"""Relative charge per path length: 1.0 = median late (>= 25 ms) track. Arms A and C only.
    q = rel_charge(d)     d needs arm, tag, x_local, y_local, tanx, tany, x_q_sum, y_q_sum, t_since_flash_ns
Corrections: gain per acquisition (gain_env.csv), 8 x 8 mm map (gainmap_*.csv), time since the flash (gain_flash.csv, >= 8 ms; the value at 8 ms is held below, where the particle mix is unknown)."""
import os,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__))
def rel_charge(d):
    G=pd.read_csv(H+'/gain_env.csv',usecols=['tag','arm','g']).drop_duplicates(['tag','arm']).set_index(['tag','arm']).g; F=pd.read_csv(H+'/gain_flash.csv'); out=pd.Series(np.nan,index=d.index)
    for a in 'AC':
        e=d[d.arm==a]
        if not len(e): continue
        m=pd.read_csv(f'{H}/gainmap_{a}.csv').set_index('c').iloc[:,0]; f=F[(F.arm==a)&(F.ms>=8)].sort_values('ms'); c=((e.x_local+200)//8).astype(int)*100+((e.y_local+200)//8).astype(int)
        g=G.reindex(pd.MultiIndex.from_arrays([e.tag,e.arm])).to_numpy(); out.loc[e.index]=np.log((e.x_q_sum+e.y_q_sum)/np.sqrt(1+e.tanx**2+e.tany**2))-g-c.map(m).fillna(0.).to_numpy()-np.interp(e.t_since_flash_ns/1e6,f.ms,f.dg)
    return np.exp(out)
if __name__=='__main__':
    T=pd.read_parquet(H+'/trkscint.parquet',columns=['arm','tag','x_local','y_local','tanx','tany','x_q_sum','y_q_sum','t_since_flash_ns']); T['q']=rel_charge(T); T['b']=pd.cut(T.t_since_flash_ns/1e6,[8,12,16,25,40,76]); T['l']=np.log(T.q); print('no gain for',T.q.isna().mean().round(4)); print(T.pivot_table(index='b',columns='arm',values='q',aggfunc='median',observed=True).round(3)); s=lambda x:(x.quantile(.84)-x.quantile(.16))/2; L=T[T.t_since_flash_ns>25e6]; print('s68 ln q',L.groupby('arm').l.agg(s).round(3).to_dict()); print('fraction > 3',(L.q>3).groupby(L.arm).mean().round(4).to_dict())
