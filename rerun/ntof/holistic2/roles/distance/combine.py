import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D='/media/ucla/work/ntof_pass2/holistic2/distance/'
t=pd.read_csv(D+'t1_joint.csv'); t['sum']=t.dD+t.dB
bias={('A','base'):(.37,.09),('A','x<150,t<.6'):(.91,.46),('C','base'):(-.81,-.86),('C','x<150,t<.6'):(-.29,-.97)}
r=[]
for k,b in bias.items():
    q=t[(t.R==k[0])&(t.v==k[1])].iloc[0]; r.append(dict(ref=k[0],v=k[1],dD=q.dD-b[0],dB=q.dB-b[1]))
r=pd.DataFrame(r); r['S_BD']=478.2+r.dD+r.dB; print(r.round(2)); m=r.groupby('ref').S_BD.mean(); S=m.mean()
print('variants without correction: rms of the sum A, C',t[(t.R=='A')&(t.v!='boot_sd')]['sum'].std().round(2),t[(t.R=='C')&(t.v!='boot_sd')]['sum'].std().round(2)); eS=2.5
print('d_D mean',239.1+r.dD.mean(),'d_B mean',239.1+r.dB.mean(),'S_BD',S,'+-',eS)
W={'BD':dict(tape=(408.,1.),contact=(np.mean([440-32.7,440-34.6]),1.),photo=(np.mean([407.0,406.8,408.5]),.9)),'AC':dict(tape=(409.,1.),contact=(np.mean([440-31.,440-31.5]),1.),photo=(np.mean([410.3,411.1,410.3]),.9))}
rows=[]
for p,w in W.items():
    v,e=np.array(list(w.values())).T; g=1/e**2; x=(v*g).sum()/g.sum(); ex=g.sum()**-.5; c2=((v-x)**2*g).sum()
    s,es=x+70.02,np.hypot(ex,.6)
    if p=='BD': g2=np.array([es**-2,eS**-2]); s2,es2=(s*g2[0]+S*g2[1])/g2.sum(),g2.sum()**-.5
    else: s2,es2=s,es
    rows.append(dict(pair=p,window=x,window_err=ex,chi2_2dof=c2,strips_doc=s,strips_doc_err=es,strips_all=s2,strips_all_err=es2,half=s2/2,half_err=es2/2,in_use=239.1 if p=='BD' else 239.6))
R=pd.DataFrame(rows); R.to_csv(D+'combined.csv',index=False); r.to_csv(D+'t1_result.csv',index=False); print(R.round(2).T)
f,ax=plt.subplots(1,2,figsize=(10,4.6),sharey=False)
for a,p,use,old in ((ax[0],'BD',478.2,468.2),(ax[1],'AC',479.2,469.2)):
    L=[('tape, 30 June',W[p]['tape']),('corner steps, 440 mm frames',W[p]['contact']),('photos, 3 dates',W[p]['photo'])]; L=[(n,(v+70.02,e)) for n,(v,e) in L]
    if p=='BD': L.append(('cosmic muons (strips)',(S,eS)))
    for i,(n,(v,e)) in enumerate(L): a.errorbar(v,-i,xerr=e,fmt='o',color='#1f5fa8' if i<3 else '#b3400f',capsize=3); a.text(466,-i+.13,n,fontsize=9)
    q=R[R.pair==p].iloc[0]; a.axvspan(q.strips_all-q.strips_all_err,q.strips_all+q.strips_all_err,color='#cfe3cf'); a.axvline(use,color='k',lw=1); a.axvline(old,color='grey',ls='--',lw=1); a.text(old+.1,.55,'window on cathode',fontsize=8,color='grey'); a.text(use+.1,.55,'in use',fontsize=8)
    a.set_xlim(465.5,484); a.set_ylim(-3.6,.8); a.set_yticks([]); a.set_xlabel(f'distance between strip planes {p[0]}-{p[1]} [mm]')
plt.tight_layout(); plt.savefig(D+'fig_distance.png',dpi=130); plt.close()
import subprocess,re
o=open(D+'t1_period.log').read(); f,ax=plt.subplots(figsize=(7.5,4.6)); lab=['runs 80-103','105-134','136-147','149','151-159']
for R_,c,mk in (('A','#1f5fa8','o'),('C','#b3400f','s')):
    for k,fi in (('dB',True),('dD',False)):
        y=[float(re.search(rf"period {R_} {re.escape(l)} .*?'{k}': (-?[\d.]+)",o)[1]) for l in lab]; n=[float(re.search(rf"period {R_} {re.escape(l)} .*?'n{k[1]}': ([\d.]+)",o)[1]) for l in lab]
        e0={'AdB':.34*np.sqrt(3653),'AdD':.47*np.sqrt(374),'CdB':.43*np.sqrt(2014),'CdD':.95*np.sqrt(554)}[R_+k]
        ax.errorbar(np.arange(5)+{'AdB':-.12,'AdD':-.04,'CdB':.04,'CdD':.12}[R_+k],y,yerr=e0/np.sqrt(n),fmt=mk,color=c,mfc=c if fi else 'w',capsize=2,label=f'distance of {k[1]}, seen from {R_}')
        w=np.array(n); mm=(np.array(y)*w).sum()/w.sum(); print(R_,k,'chi2/4 of constant',(((np.array(y)-mm)/(e0/np.sqrt(w)))**2).sum().round(1))
ax.axhline(0,color='k',lw=1); ax.set_xticks(range(5),['27-29 Jul','30 Jul-4 Aug','4-5 Aug','6-7 Aug','7-9 Aug']); ax.set_ylabel('fitted minus 239.1 mm [mm]'); ax.legend(fontsize=8,ncol=2); ax.set_ylim(-9,8); plt.tight_layout(); plt.savefig(D+'fig_stability.png',dpi=130)
