"""ratio.py -- triggers above a plastic energy cut per nominal pulse: B4C, no target, 3He of the same week, production; time bins; cosmics subtracted; bars A1 A2 B1 B2 C1 C2 D1 (D2 had no usable gain in July) -> ratio.csv"""
from gain import *; import json
GG=pd.read_csv('gain.csv').pivot(index='bar',columns='cfg',values='g'); GG['prod']=1.; BARS=['A1','A2','B1','B2','C1','C2','D1']
C=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic2/yield/cos.parquet'); LV=json.load(open('/media/ucla/work/ntof_pass2/holistic2/yield/expo.json'))['cos_live_ms']
TB=np.array([4,6,8,10,12,14,17,20.]); CUT=[3.3,4,5,6,7,7.75,8.5,9.5,11]; CUT=np.array(CUT)
def en(d,c):
    b=np.array([ARM[a]+str(k) for a,k in zip(d.arm,d.bar)]); E=np.zeros(len(d))
    for n in set(b): m=b==n; E[m]=S.plastic_MeV(d.p[m]/GG.loc[n,c],n)[0] if n in BARS else 0
    return E,b
def cos():
    p=C[['p1','p2']].to_numpy(); a=C.arm.to_numpy(); w=C[['s0','s1','s2','s3']].max(axis=1).to_numpy(); ED=np.array([[S.edge(f'{x}{k}') for k in(1,2)] for x in ARM]); i=(p/ED[a]).argmax(1); E=np.zeros(len(C))
    for x in range(4):
        for k in(0,1): m=(a==x)&(i==k); n=ARM[x]+str(k+1); E[m]=S.plastic_MeV(p[m,k],n)[0] if n in BARS else 0
    return E[w>=WT[a]],a[w>=WT[a]]
def tab(c,arms=(0,1,2,3)):
    d=load(c); d=d[(d.w>=WT[d.arm])&d.arm.isin(arms)]; E,b=en(d,c); q=Q(c); nb=pd.read_csv('cache/bunches.csv'); nb=nb[nb.cfg==c].nb.sum(); Ec,ac=cos(); Ec=Ec[np.isin(ac,arms)]; t=d.t_us/1e3; o={}
    for e in CUT:
        s=(np.histogram(t[E>=e],TB,weights=d.sg[E>=e])[0]); v=np.histogram(t[E>=e],TB)[0]; k=(Ec>=e).sum(); cb=k/LV*np.diff(TB)*nb; o[e]=((s-cb)/q,np.sqrt(v+1+(cb**2/max(k,1)))/q)
    return o
if __name__=='__main__':
    T={c:tab(c) for c in('B4C','3Hew','prod','Pb','none') if c!='none'}; rows=[]
    for e in CUT:
        for c in('B4C','3Hew','prod','Pb'):
            y,s=T[c][e]; rows.append(dict(cut=e,cfg=c,**{f't{TB[i]:.0f}':y[i] for i in range(len(y))},n10_20=y[3:].sum(),e10_20=(s[3:]**2).sum()**.5))
    R=pd.DataFrame(rows); R.to_csv('ratio.csv',index=False); print(R.round(3).to_string())
    for ref in('3Hew','prod'):
        print('B4C /',ref); 
        for e in CUT: a,sa=T['B4C'][e]; b,sb=T[ref][e]; f=lambda i:(a[i].sum()/b[i].sum(),a[i].sum()/b[i].sum()*np.hypot((sa[i]**2).sum()**.5/a[i].sum(),(sb[i]**2).sum()**.5/b[i].sum())); print(e,*['%.3f+-%.3f'%f(i) for i in(slice(0,2),slice(2,4),slice(4,6),slice(6,7),slice(3,7))])
