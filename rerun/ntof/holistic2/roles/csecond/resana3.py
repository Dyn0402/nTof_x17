"""resana3.py -- is the sharing in the y view a fixed property of the place? rank correlation of 'centre minus sides' between pairs of events with the same x strip, same y strip, same cell; and against the x position modulo the 0.78 mm pitch"""
from resana import *; from scipy.stats import spearmanr
for a in 'AC':
    q=pd.read_parquet(O+f'cen_{a}y.parquet'); P,_,_=load(a); px=P[P.plane=='x'].set_index(['tag','event_id']); j=px.reindex(pd.MultiIndex.from_frame(q[['tag','event_id']])); q['xoff']=j.off.to_numpy(); q['xp0']=j.p0.to_numpy(); q['xch']=j.ch.to_numpy(); q['xpk']=j.peak.to_numpy(); q['rk']=q.cen.rank(pct=True); q=q.dropna(subset=['cen','xp0']).reset_index(drop=True)
    print(a,'n',len(q),'by x offset in the pitch: centre median',q.groupby(pd.cut(q.xoff,np.linspace(-.39,.39,7)),observed=True).cen.median().round(1).tolist(),'68 half',q.groupby(pd.cut(q.xoff,np.linspace(-.39,.39,7)),observed=True).cen.apply(lambda v:np.diff(np.percentile(v,[16,84]))[0]/2).round(1).tolist())
    rng=np.random.default_rng(1); i,k=np.triu_indices(len(q),1); dx=abs(q.xp0.to_numpy()[i]-q.xp0.to_numpy()[k]); dy=abs(q.p0.to_numpy()[i]-q.p0.to_numpy()[k]); rk=q.rk.to_numpy()
    for l,m in (('|dx|<0.2',dx<.2),('|dx|<0.4',dx<.4),('0.4-0.8',(dx>.4)&(dx<.8)),('0.8-1.6',(dx>.8)&(dx<1.6)),('1.6-5',(dx>1.6)&(dx<5)),('dx<0.4 & dy<30',(dx<.4)&(dy<30)),('|dy|<0.4',dy<.4),('dy 0.4-0.8',(dy>.4)&(dy<.8)),('both<5',(dx<5)&(dy<5)),('both<2',(dx<2)&(dy<2))):
        n=m.sum(); c=12*np.mean((rk[i[m]]-.5)*(rk[k[m]]-.5)); print(f'   {l:16s} pairs {n:5d} corr {c:.3f} ± {1/np.sqrt(n):.3f}')
