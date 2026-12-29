"""walltrig.py -- effect of the refitted wall scale and width (wallfit.csv) on the simulated triggers per 12B decay and on the yield."""
import closure as C; from closure import *
W=pd.read_csv('wallfit.csv').groupby('grp')[['scale','a']].mean(); r=New(2,'K'); N0=run(r,None); W0_=S.W.copy()
for g in W.index:
    if g!='D4': S.W.loc[g,'k']*=W.scale[g]; S.W.loc[g,'a']=W.a[g]
C._cl.clear(); N1=run(r,None); print('old wall',{c:round(v) for c,v in N0[0].items()}); print('new wall',{c:round(v) for c,v in N1[0].items()}); print('by arm hw',{a:(round(N0[2][a]['hw']),round(N1[2][a]['hw'])) for a in ARM}); 
