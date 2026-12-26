"""budget.py -- (e) budget of the late own-trigger tracks, % of all.  Centre = mean of 'base' and 'carbon + free chamber' (liquid free at 0 / liquid by carbon); error = half range over the accepted variants (+) 10 % statistics and simulation of each class.
'capsule, within 60 mm' is the remainder of the fit; 'unknown' = measured far tracks - far model, so it is a real residual only beyond 60 mm. -> budget.csv, fig_budget.png, fig_fit.png, fig_sspec.png"""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=pd.read_csv('sysfit.csv').set_index('fit'); P=pd.read_csv('props.csv'); P=P[P.own].drop_duplicates('arm').set_index('arm'); ok=['base','arm factors free','tail prior x2','class error 25 %','inward x0.7','inward x1.3','carbon + free chamber','carbon + free chamber, inward x1.3','carbon + free chamber, inward x0.7']; mid=S.loc[['base','carbon + free chamber']].mean(); V=S.loc[ok]; R=[]
cols=['plastic','wall','liquid','chamber']; UN={'A':.04,'C':.03,'D':.035}
for a in 'ACD':
    c=100*P.cos[a]/P.n[a]; k=1-c/100; g=lambda q:(100*mid[q]*k,100*np.hypot((V[q].max()-V[q].min())/2,.10*mid[q])*k); r=[('cosmics',c,.08*c,c*P.c60[a]*P.n[a]*0+100*P.c60[a]*(P.f60[a]*k+P.c60[a]*0)/(1-P.c60[a]))]
    r.append(('unrelated track',UN[a],.02,np.nan)); tot=0; e2=0; ff=0; fe=0
    for s in cols: x,e=g(f'trk_{s}_{a}'); f,f_e=g(f'far_{s}_{a}'); r.append((f'12B in {s}'+(' + vessel' if s=='liquid' else 's' if s=='chamber' else ''),x,e,f)); tot+=x; e2+=e*e; ff+=f; fe+=f_e**2
    f,e=g(f'far_caps_{a}'); e=100*{'A':.0040,'C':.0040,'D':.0040}[a]*k; r.append(('capsule 12B, > 60 mm',f,e,f)); ff+=f; fe+=e*e; far=100*P.f60[a]*k; unk=far-ff; eu=np.hypot(fe**.5,.04); r.append(('unknown',unk,eu,unk)); rest=100-sum(z[1] for z in r); r.append(('capsule 12B, < 60 mm',rest,(e2+e*e+(.08*c)**2)**.5,0.))
    for z in r: R.append(dict(arm=a,source=z[0],share=z[1],err=z[2],beyond60=z[3]))
R=pd.DataFrame(R); R.to_csv('budget.csv',index=False); print(R.pivot_table(index='source',columns='arm',values=['share','err','beyond60'],sort=False).round(2).to_string()); print(R.groupby('arm')[['share','beyond60']].sum()); print('noncaps trigger share',V.noncaps_trig.min(),V.noncaps_trig.max(),mid.noncaps_trig)
plt.rcParams.update({'font.size':10.5,'axes.grid':True,'grid.alpha':.25,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'legend.frameon':False}); C={'A':'#2a6fbb','C':'#d9741a','D':'#3a8f5a'}
od=['capsule 12B, < 60 mm','capsule 12B, > 60 mm','12B in chambers','12B in plastic','12B in wall','12B in liquid + vessel','cosmics','unrelated track','unknown']; f,ax=plt.subplots(1,2,figsize=(10.5,4.8),gridspec_kw=dict(width_ratios=[1,2.6]),sharey=True)
for j,(a,c) in enumerate(C.items()):
    q=R[R.arm==a].set_index('source').loc[od]; y=np.arange(len(od))[::-1]+(1-j)*.2
    for x in ax: x.errorbar(q.share,y,xerr=q.err,fmt='o',ms=5,color=c,label=f'arm {a}')
ax[0].set_xlim(91.5,96.5); ax[1].set_xlim(-1.2,4.2); ax[1].axvline(0,color='#555',lw=.8); ax[0].set_yticks(np.arange(len(od))[::-1]); ax[0].set_yticklabels([o.replace('capsule 12B','12B in the capsule').replace('12B in chambers','12B in or at the chambers') for o in od]); ax[1].legend(loc='lower right'); ax[0].set_xlabel('share of late tracks [%]'); ax[1].set_xlabel('share of late tracks [%]'); f.suptitle('Late tracks with an own-arm trigger, 25-74 ms: the parts add up to 100 %',fontsize=11); f.tight_layout(); f.savefig('fig_budget.png')
s=pd.read_csv('sspec.csv'); SH=pd.read_csv('shape.csv'); SH=SH[SH.fit=='both'].set_index('arm'); TS=pd.read_csv('tailshape.csv').set_index('lo'); f,ax=plt.subplots(1,3,figsize=(11,4.2),sharey=True); K=[('chamber','#3a8f5a','born in chambers'),('plastic','#d9741a','born in plastics'),('wall','#8a5fb0','born in walls'),('caps','#b9c6d6','capsule tail (measured kink shape)')]
for x,a in zip(ax,'ACD'):
    q=s[(s.arm==a)&(s.lo>=60)].copy(); q['caps']=TS[a].to_numpy()*SH['tail'][a]; q['chamber']*=SH['chamber'][a]; b=np.zeros(len(q)); 
    for k,c,l in K[::-1]: x.bar(q.lo+10,q[k]*100,20,bottom=b,color=c,label=l); b+=q[k].to_numpy()*100
    x.errorbar(q.lo+10,q.data*100,q.e*100,fmt='o',ms=4,color='#222',label='data, odd run blocks'); x.set_title(f'arm {a}'); x.set_xlabel('miss of the capsule axis [mm]')
ax[0].set_ylabel('share of late tracks per 20 mm [%]'); ax[2].legend(fontsize=9); f.tight_layout(); f.savefig('fig_sspec.png')
