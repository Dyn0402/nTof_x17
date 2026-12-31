from lib import *
d=load(True); d=d[(d.since>90)&(d.next>90)]; d=norm(d); print(d.groupby('arm').size().to_dict())
g=np.diff(T); J=[j for j in np.where((g>4*3600)&(T[:-1]>1.785e9))[0]]
# events in both A and C = crossing muons
k=['tag','event_id']; ac=d[d.arm.isin(['A','C'])].groupby(k).arm.transform('nunique'); d['ac']=False; d.loc[ac.index,'ac']=ac.values==2
d['st']=d.stamp
rows=[]
for a in 'ACD':
    for j in J:
        q=d[(d.arm==a)&(d.u>T[j])&(d.u<T[j+1])]; h=(q.u-T[j])/3600; o=[]
        for l,u in ((0,1.5),(1.5,3),(3,5),(5,8),(8,13),(13,23)):
            z=q[(h>=l)&(h<u)]
            if len(z)<300: continue
            r=(z.rx+z.ry)/2+.0055*z.P; dur=z.groupby('st').u.agg(lambda x:x.max()-x.min()).sum()/3600; c=z.ac
            o.append((round(h[z.index].mean(),1),len(z)/dur,*r.quantile([.1,.25,.5,.75,.9]),r[c].median() if c.sum()>50 else np.nan,c.sum(),1.25*r[c].std()/max(c.sum(),1)**.5))
        o=np.array(o)
        if len(o)<2: continue
        print(a,pd.Timestamp(T[j],unit='s').strftime('%d%b'),'h',o[:,0].tolist(),'rate/h',o[:,1].round(0).tolist()); print('   rise q10,25,50,75,90 (last-first)',(o[-1,2:7]-o[0,2:7]).round(3).tolist(),'| A-C crossing median rise',(o[:,7]-o[0,7]).round(3).tolist(),'n',o[:,8].astype(int).tolist(),'e',np.nanmax(o[:,9]).round(3))
