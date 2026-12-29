"""final2.py -- replaces final_pairs.py (29 Dec, after the correction of the event key): second tracks per tracked capture event, data (paircap*.csv) against Geant4 = share of capsule tracks (peak.csv) x capsule captures + rest x captures in the frames, expectation of eff2.py (all classes, own digitised captures).
Column cal: late 12B data / second's expectation without the sheet (nosheet_final.csv, 25 mm capsule), ratio_cal = ratio / cal. -> pairs_final.csv, fig_pairs.png"""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False})
X=pd.read_csv('exp_second.csv').set_index(['arm','src','eff']); P=pd.read_csv('peak.csv').query("cls=='both'"); V={t:pd.read_csv(f'paircap{t}.csv').query("cls=='both' and sel=='all'") for t in ('','_KS09','_KS11','_LS40','_FS099','_FS101')}; N=pd.read_csv('/media/ucla/work/ntof_pass2/holistic3/second/nosheet_final.csv').query("build=='n12'").set_index('arm'); COM=.05; O=[]
WN=((8,12),(12,25),(8,25))
for a in 'AC':
    cal,ecal=N.ratio[a],N.err[a]
    for lo,hi in WN:
        p=P[(P.arm==a)&(P.lo>=lo)&(P.hi<=hi)]; sh=p.caps.sum()/p.total.sum(); m=lambda c,e:sh*X.loc[(a,'capsule',e),c]+(1-sh)*X.loc[(a,'frames',e),c]; q2=lambda c,e:np.hypot(sh*X.loc[(a,'capsule',e),c],(1-sh)*X.loc[(a,'frames',e),c]); ex=m('total','own eff'); ex12=m('total','12B eff'); eex=np.sqrt(q2('stat','own eff')**2+m('e_class','own eff')**2+m('e_edge','own eff')**2+(.05*(X.loc[(a,'capsule','own eff'),'total']-X.loc[(a,'frames','own eff'),'total']))**2); fac=.045*ex      # .045: real/digitised factor (bench_own.csv)
        for h in ('all','even','odd'):
            g=lambda t:V[t][(V[t].arm==a)&(V[t].lo==lo)&(V[t].hi==hi)&(V[t].half==h)].iloc[0]; q=g(''); sy=np.sqrt(((g('_KS11').fcap-g('_KS09').fcap)/4)**2+((g('_FS101').fcap-g('_FS099').fcap)/2)**2+(g('_LS40').fcap-q.fcap)**2); d=q.fcap; e=np.hypot(q.err,sy); r=d/ex
            O.append(dict(arm=a,lo=lo,hi=hi,half=h,data=d,stat=q.err,sys=sy,share=sh,exp=ex,eexp=np.hypot(eex,fac),exp_12Beff=ex12,ratio=r,e_ind=r*np.hypot(e/d,np.hypot(eex,fac)/ex),cal=cal,ecal=ecal,ratio_cal=r/cal,ec_ind=r/cal*np.sqrt((e/d)**2+(eex/ex)**2+(ecal/cal)**2),late=q.fb,elate=q.efb,late_exp=N.expected[a]/1000,elate_exp=N.exp_err[a]/1000))
O=pd.DataFrame(O)
for (lo,hi,h),z in O.groupby(['lo','hi','half']):
    c=lambda r,e:((z[r]/z[e]**2).sum()/(1/z[e]**2).sum(),(1/z[e]**2).sum()**-.5); r,s=c('ratio','e_ind'),c('ratio_cal','ec_ind'); O.loc[len(O)]=dict(arm='both',lo=lo,hi=hi,half=h,ratio=r[0],e_ind=r[1],ratio_cal=s[0],ec_ind=s[1])
O['err']=np.hypot(O.e_ind,COM*O.ratio); O['err_cal']=np.hypot(O.ec_ind,COM*O.ratio_cal); O=O.sort_values(['arm','lo','hi','half']); O.to_csv('pairs_final.csv',index=False); pd.set_option('display.width',240); print(O[['arm','lo','hi','half','data','stat','sys','share','exp','eexp','exp_12Beff','ratio','err','cal','ratio_cal','err_cal','late','late_exp']].round(3).to_string(index=False))
f,(ax,bx)=plt.subplots(1,2,figsize=(9.2,3.9),gridspec_kw=dict(width_ratios=[1.35,1])); lab=[]; x=0
for a in 'AC':
    for lo,hi in WN[:2]:
        z=O[(O.arm==a)&(O.lo==lo)&(O.hi==hi)&(O.half=='all')].iloc[0]; ax.fill_between([x-.32,x+.32],z.exp-z.eexp,z.exp+z.eexp,color='#e8a0a0',alpha=.75,lw=0,label='Geant4, no sheet' if x==0 else None); ax.errorbar(x,z.data,np.hypot(z.stat,z.sys),fmt='o',color='#2a6fbb',capsize=2,label='data' if x==0 else None); lab.append(f'{a}\n{lo}–{hi} ms'); x+=1
    ax.fill_between([x-.32,x+.32],z.late_exp-z.elate_exp,z.late_exp+z.elate_exp,color='#e8a0a0',alpha=.75,lw=0); ax.errorbar(x,z.late,z.elate,fmt='o',color='#2a6fbb',capsize=2); lab.append(f'{a}\nlate ¹²B'); x+=1.5
ax.set_xticks([0,1,2,3.5,4.5,5.5],lab,fontsize=9); ax.set_ylabel('events with a second track (%)'); ax.set_ylim(0,1.6); ax.legend(frameon=False,fontsize=9); ax.set_title('Captures and late ¹²B',fontsize=10.5)
for k,(lo,hi) in enumerate(WN):
    for j,(a,c) in enumerate((('A','#2a6fbb'),('C','#d98324'),('both','#333333'))):
        z=O[(O.arm==a)&(O.lo==lo)&(O.hi==hi)&(O.half=='all')].iloc[0]; bx.errorbar(k+(j-1)*.22,z.ratio,z.err,fmt='o',color=c,capsize=2,label=dict(A='chamber A',C='chamber C',both='both')[a] if k==0 else None); bx.errorbar(k+(j-1)*.22+.08,z.ratio_cal,z.err_cal,fmt='o',mfc='w',color=c,capsize=2,label='open: scaled to late ¹²B' if (k,j)==(0,2) else None)
bx.axhline(1,color='#999',ls=':'); bx.set_xticks(range(3),[f'{l}–{h} ms' for l,h in WN]); bx.set_ylabel('second tracks, data / Geant4'); bx.set_ylim(0,2.6); bx.legend(frameon=False,fontsize=8.5,ncol=2,loc='upper right'); f.tight_layout(); f.savefig('fig_pairs.png',dpi=150)
