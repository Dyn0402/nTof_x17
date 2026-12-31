"""budget.py -- flash charge of round 9, minus the false 36Ar reactions, plus the late charge -> budget.json, budget.csv, fig1_budget.png, fig2_fluct.png (+ csv)"""
import json,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
A=pd.read_csv('ar36.csv').set_index('tag'); R=json.load(open('ratio.json')); L=pd.read_csv('late.csv'); T=('none','b4c','he')
OLD=dict(none=(5.34,.31),b4c=(10.24,.32),he=(13.07,.37)); SL=dict(none=(.17,.08),b4c=(2.91,.11),he=(1.01,.14)); MS=dict(none=(18.40,11.2,32.2),b4c=(22.95,17.0,41.3),he=(28.33,21.3,50.1))
ST=dict(none=['none_S.1'],b4c=['b4c_S.1','b4c_S.2'],he=['he_S.1','he_S.2']); NT=dict(none=['none_new_N.1'],b4c=[f'b4c_new_N.{i}' for i in(1,2,3)],he=[f'he_new_N.{i}' for i in(1,2,3)])
h=L[(L.target=='halo')&(L.t0>=.1)]; H=(h.e.sum(),np.hypot.reduce(h.err)); hh=L[L.target=='halo']; print('field outside the beam, later than .1 ms: %.2f +- %.2f; before %.2f (already in the budget); cross-check only: the measured pulses contain it'%(*H,hh[hh.t0<.1].e.sum()))
O={}
for t in T:
    a=A.loc[ST[t]]; f=a.false.sum()/a.total.sum(); ef=np.hypot.reduce(a.e)/a.total.sum(); fs=SL[t][0]*f; n=A.loc[NT[t]]; fn=n.false.mean(); en=np.hypot.reduce(n.e)/len(n); F=fs+fn; eF=np.hypot(SL[t][0]*ef,en)
    r=R[t]; real=SL[t][0]-fs; add=r['data_other']+r['data_478']-real; ea=np.hypot(r['data_other_err'],np.hypot(.08*r['g4_478'],.8*r['g4_478_err'])) ; ea=np.hypot(ea,SL[t][0]*ef)
    new=OLD[t][0]-F+add; e=np.sqrt(OLD[t][1]**2+eF**2+ea**2); d,lo,hi=MS[t]
    O[t]=dict(old=OLD[t][0],e_old=OLD[t][1],false=F,e_false=eF,clean=OLD[t][0]-F,late_added=add,e_late=ea,new=new,e_new=e,meas=d,lo=lo,hi=hi,ratio_old=OLD[t][0]/d,ratio_clean=(OLD[t][0]-F)/d,ratio=new/d,r_lo=new/hi,r_hi=new/lo,late_gt1ms=r['data_other_gt1ms']+r['data_478_gt1ms'],missing=d-new)
    print(t,{k:round(float(v),2) for k,v in O[t].items()})
g=lambda k:O['he'][k]/O['none'][k]; print('3He/none old %.2f clean %.2f new %.2f'%(g('old'),g('clean'),g('new')),' B4C/3He',round(O['b4c']['clean']/O['he']['clean'],2),round(O['b4c']['new']/O['he']['new'],2)); print('missing',[round(O[t]['missing'],1) for t in T])
json.dump(O,open('budget.json','w'),indent=1,default=float); pd.DataFrame(O).T.to_csv('fig1_budget.csv')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999','text.color':'#191919'}); C=['#257de0','#f47230','#00b894']
fig,ax=plt.subplots(figsize=(8,3.8)); N=dict(none='no target',b4c='B₄C disc',he='³He capsule')
for i,t in enumerate(T):
    o=O[t]; ax.errorbar(o['meas'],i-.27,xerr=[[o['meas']-o['lo']],[o['hi']-o['meas']]],fmt='o',ms=8,color='#191919',lw=2,label='measured (supply current)' if i==0 else None)
    c=max(o['clean'],0); ad=max(o['late_added'],0); ax.barh(i+.1,c,.24,color=C[0],label='simulated, false argon reactions removed' if i==0 else None); ax.barh(i+.1,ad,.24,left=c+.06,color=C[1],label='late charge from slow neutrons, added here' if i==0 else None); ax.barh(i+.36,o['false'],.16,left=c,color='none',edgecolor=C[2],lw=1.5,label='false argon reactions, now removed' if i==0 else None)
    ax.text(o['new']+.6,i+.1,'%.1f'%o['new'],va='center'); ax.text(o['meas'],i-.4,'%.0f'%o['meas'],ha='center',va='bottom')
ax.set_yticks(range(3),[N[t] for t in T]); ax.invert_yaxis(); ax.set_ylim(2.6,-.75); ax.set_xlabel('electrons freed in the gas of one chamber per pulse of 8.5 × 10¹² protons [10⁶]'); ax.set_xlim(0,52); ax.grid(axis='x',color='#eee'); ax.set_axisbelow(True); ax.legend(frameon=False,fontsize=8.5,loc='lower center',bbox_to_anchor=(.45,1.0),ncol=2); fig.tight_layout(); fig.savefig('fig1_budget.png',dpi=150)
q=pd.read_json('fluct_data.json'); q=q[(q['drop']>=100)&(q['drop']<=180)].copy(); k=np.where(q.cls=='ded',1,1/2.06); q['tot']=q.rv*k*100; q['etot']=q.e*k*100; q['loc']=(q.loc_x+q.loc_y)/2*k*100; q[['drop','cls','tot','etot','loc']].to_csv('fig2_fluct.csv',index=False)
fig,ax=plt.subplots(figsize=(8,3.8)); ax.axhspan(.47,.65,color='#257de0',alpha=.18,lw=0); ax.axhline(.56,color='#257de0',lw=2); V=534.75-q['drop']
for c,m,o,n in(('ded','o',-.9,'large pulses'),('par','s',.9,'small pulses, divided by 2.06')):
    z=q.cls==c; ax.errorbar(V[z]+o,q.tot[z],yerr=q.etot[z],fmt=m,ms=7,color='#f47230',lw=1.5,label='measured, all, '+n); ax.plot(V[z]+o,q['loc'][z],m,ms=7,mfc='w',mew=1.8,color='#00906f',label='measured, local deposits, '+n)
ax.text(438.5,.655,'Geant4 (band: error)',ha='right',color='#191919',va='bottom'); ax.axhline(.56/4,color='#666',ls='--',lw=1.2); ax.text(438.5,.15,ha='right',s='Geant4 with 4 times as many particles',color='#666',va='bottom'); ax.set_ylim(0,2); ax.set_xlabel('voltage of the resistive layer, chamber A, run_6 (no target) [V]'); ax.set_ylabel('relative variance of the\ncharge of a large pulse [%]'); ax.legend(frameon=False,fontsize=8.5,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.0)); ax.set_xlim(350,440); fig.tight_layout(); fig.savefig('fig2_fluct.png',dpi=150)
