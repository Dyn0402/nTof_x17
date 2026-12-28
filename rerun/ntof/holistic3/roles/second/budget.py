"""budget.py -- data / expectation after each step, light material that would fill the rest -> budget.csv, fig_budget.png"""
from lib2 import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=pd.read_csv('ratio_base.csv').set_index(['arm','half']); WR=pd.read_csv('wrap19.csv').set_index(['arm','sample']); Q=pd.read_parquet('sim_pairs.parquet'); S9={'A':(21.,11.),'C':(38.,10.)}; out=[]
for a in 'AC':
    r=R.loc[(a,'all')]; f,fe=S9[a]; dw=WR.expected[a,'w19']-WR.expected[a,'full']; we=WR.change_err[a,'w19']*r.expected
    for n,m,e in (('12B simulation, drawn wrap',r.expected,r.exp_err),('+ false tracks (S9)',r.expected+f,np.hypot(r.exp_err,fe)),('+ 1.9 mm wrap',r.expected+f+dw,np.sqrt(r.exp_err**2+fe**2+we**2))): out.append(dict(arm=a,step=n,expected=m,exp_err=e,data=r.data,data_err=r.data_err,ratio=r.data/m,err=r.data/m*np.hypot(r.data_err/r.data,e/m),rest=r.data-m,rest_err=np.hypot(r.data_err,e)))
    q=Q[(Q.arm==a)&(Q.kind=='pair')]; z=q.groupby('born').w.sum(); print(a,'found per 1e5 by birth place',z.round(1).to_dict())
    for o in out[-2:]: print('   ',o['step'],'rest %.0f +- %.0f per 1e5 = %.0f +- %.0f mg/cm2 of light material between capsule and window (air 28 mg/cm2 gives %.0f)'%(o['rest'],o['rest_err'],28*o['rest']/z['air'],28*o['rest_err']/z['air'],z['air']))
o=pd.DataFrame(out); o.to_csv('budget.csv',index=False); print(o.round(3).to_string())
for s,g in o.groupby('step',sort=False): w=1/g.err**2; print(s,'both chambers %.3f +- %.3f (errors taken as independent)'%((w*g.ratio).sum()/w.sum(),w.sum()**-.5))
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False}); f,x=plt.subplots(figsize=(6.6,4.2)); st=list(o.step.unique())
for a,c,d in (('A','#1f5fa8',-.07),('C','#b03a5b',.07)): g=o[o.arm==a]; x.errorbar(np.arange(3)+d,g.ratio,g.err,fmt='o',color=c,label=f'chamber {a}')
x.axhline(1,color='#999',ls=':'); x.set_xticks(range(3),['12B simulation,\ndrawn wrap (0.9 mm)','with false tracks from\nelectron + noise','with a 1.9 mm wrap\n(photo, not confirmed)']); x.set_ylabel('Second tracks, data / expectation'); x.set_ylim(.8,1.5); x.set_xlim(-.4,2.4); x.legend(); f.tight_layout(); f.savefig('fig_budget.png',dpi=150)
