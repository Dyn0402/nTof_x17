"""final.py -- final table: data / simulation for the three capsule builds, A, C and both -> ratio.csv, fig_builds.png (replaces fig_budget.png)"""
from lib2 import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B=pd.read_csv('ratio_base.csv').set_index(['arm','half']); X=pd.read_csv('builds_raw.csv').set_index(['arm','sample']); S9=pd.read_csv('s9.csv'); S9=S9[S9.k==-1].set_index('arm'); rows=[]
NM=dict(w09='drawn: 0.6 Al + 0.9 fibre, 23.0 mm',p12='published: 0.5 Al + 1.2 fibre, 25.0 mm',w19='photo diameter on the drawn liner: 0.6 Al + 1.9 fibre, 25.0 mm')
for k,n in NM.items():
    Y=[]
    for a in 'AC':
        r=B.loc[(a,'all')]; f,fe=S9.rate[a],S9.err[a]
        if k=='w09':    # full sample and the short runs together: weighted mean of the found pairs
            u,v=X.loc[(a,'full')],X.loc[(a,'w09')]; w=1/u.found_err**2,1/v.found_err**2; found=(w[0]*u.found+w[1]*v.found)/sum(w); fo=sum(w)**-.5; near=u.near
        else: u=X.loc[(a,k)]; found,fo,near=u.found,u.found_err,u.near
        rest=r.rest*near/X.near[a,'full']; xr=r.expected-r.pair-r.rest; base=np.sqrt(max(r.exp_err**2-X.found_err[a,'full']**2,0)); m=found+rest+xr+f; e=np.sqrt((base*m/r.expected)**2+fo**2+fe**2); q=r.data/m; Y.append((q,q*np.hypot(r.data_err/r.data,e/m),q*np.sqrt((r.data_err/r.data)**2+(fo**2+fe**2)/m**2+(base/r.expected)**2*.8)))
        rows.append(dict(build=k,name=n,arm=a,half='all',data=r.data,data_err=r.data_err,pairs=found,pairs_err=fo,rest=rest,xray=xr,false=f,false_err=fe,expected=m,exp_err=e,ratio=q,err=Y[-1][1],tracked_per_decay=X.tracked_per_decay[a,k],tracked_per_decay_err=X.tracked_per_decay[a,k]/X.tracked[a,k]**.5,true_pairs=X.true24[a,k],true_err=X.true24_err[a,k],rel_drawn=X.tracked_per_decay[a,k]/X.tracked_per_decay[a,'w09']))
    w=[1/y[1]**2 for y in Y]; c=.05; rows.append(dict(build=k,name=n,arm='both',half='all',ratio=sum(v*y[0] for v,y in zip(w,Y))/sum(w),err=np.hypot(sum(w)**-.5,c)))    # c: part common to both chambers (geometry, physics list 5 %)
for h in ('even','odd'):
    for a in 'AC': r=B.loc[(a,h)]; rows.append(dict(build='w09',name='drawn, '+h+' runs, without false tracks',arm=a,half=h,data=r.data,data_err=r.data_err,expected=r.expected,exp_err=r.exp_err,ratio=r.ratio,err=r.err))
o=pd.DataFrame(rows); o.to_csv('ratio.csv',index=False); print(o.drop(columns='name').round(3).to_string())
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False}); f,x=plt.subplots(figsize=(6.9,4.2))
for a,c,d in (('A','#1f5fa8',-.12),('C','#b03a5b',0),('both','#333',.12)): g=o[(o.arm==a)&(o.half=='all')]; x.errorbar(np.arange(3)+d,g.ratio,g.err,fmt='s' if a=='both' else 'o',color=c,label='both chambers' if a=='both' else f'chamber {a}')
x.axhline(1,color='#999',ls=':'); x.set_xticks(range(3),['drawn\n0.6 mm Al + 0.9 mm fibre','published\n0.5 mm Al + 1.2 mm fibre','25 mm on the drawn liner\n0.6 mm Al + 1.9 mm fibre'],fontsize=9); x.set_ylabel('Second tracks, data / simulation'); x.set_ylim(.8,1.6); x.set_xlim(-.45,2.45); x.legend(); f.tight_layout(); f.savefig('fig_builds.png',dpi=150)
