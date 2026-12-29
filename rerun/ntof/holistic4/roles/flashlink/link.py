"""link.py -- one field outside the beam for the flash and for the early pulses. The field of the hall simulation is multiplied by f. Needed f from: flash charge (none, 3He), soft and hard early pulses (3 targets x 3 times), n_TOF's dose. -> link.csv, fig_link.png
Early numbers per 7e12 p from room (base_data/base_mc in three time windows) and edge_split.csv."""
import os,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from red import load,s
W=os.path.dirname(os.path.abspath(__file__))+'/'; Rm='/media/ucla/work/ntof_pass2/holistic3/room/'; SC=.86
def flash(tag): A,_=load(tag); m=A['q'].mean(1); return s(A,m,A['ib']==1),s(A,m,A['ib']==0),A['q'][:,[2,3]].mean(1),A
o=[]; F={t:flash(x)[:2] for t,x in {'none':'m_none','3He':'m_he','B4C':'m_b4c'}.items()}
slow=load('slow_he')[0]; sl=s(slow,slow['q'].mean(1))[0]/1e6; print('neutrons < 1 keV in the beam, 3He: %.2fe6'%sl)
# measured primaries per 8.5e12 p: A and C mean, HV current / (cosmic gain x 1.33 non-proportional part); range = gain +35/-25 % and target ratio
M3=(170/1.32/2.5e4+121/1.34/2.3e4)/2/1.602e-10/1e6; print('measured 3He %.1fe6'%M3)
MS={'3He':(M3,M3/1.33,M3*1.33*1.33),'none':(M3/1.54,M3/1.54/np.exp(np.hypot(.40,.29)),M3/1.54*np.exp(np.hypot(.39,.40))),'B4C':(M3*.81,M3*.81/1.35,M3*.81*1.8)}
for t in F:
    b,f=[x[0]/1e6*SC for x in F[t]]; eb,ef=[x[1]/1e6*SC for x in F[t]]; b+=sl if t=='3He' else 0; tot=b+f; m,lo,hi=MS[t]
    o.append(dict(obs='flash',target=t,t='',data=m,base=b,field=f,f=(m-b)/f,flo=(lo-b)/f,fhi=(hi-b)/f)); print(f'{t}: simulated beam {b:.2f}+-{eb:.2f} field {f:.2f}+-{ef:.2f} total {tot:.2f}; measured {m:.1f} ({lo:.1f}-{hi:.1f}) -> sim/data {tot/m:.2f} ({tot/hi:.2f}-{tot/lo:.2f}), f {(m-b)/f:.1f} ({(lo-b)/f:.1f}-{(hi-b)/f:.1f})')
E=pd.read_csv(W+'edge_split.csv').groupby(['set','win','t']).agg(n=('n','sum'),e=('e',lambda x:(x**2).sum()**.5)); TW={'1-4':'_t1.0079-4','4-7':'_t4-7','7-20':'_t7-19.95'}; Y={}
for w,tag in TW.items():
    d=pd.read_csv(Rm+f'base_data{tag}.csv').groupby('per')[['soft','hard']].sum(); g=pd.read_csv(Rm+f'base_mc{tag}.csv').groupby('set')[['soft','hard','v_soft','v_hard']].sum()
    for t in('none','B4C','3He'):
        for x in('soft','hard'): Y[t,x,w]=(d.loc[t,x],g.loc[t,x],g.loc[t,'v_'+x]**.5)
for pb in('nolead','lead'):
    for t in('none','B4C','3He'):
        for x in('soft','hard'):
            k=('3He' if t=='3He' and pb=='lead' else 'none')+' '+pb; dd=[Y[t,x,w] for w in TW]; D,B,V=[sum(z[i] for z in dd) for i in(0,1)]+[sum(z[2]**2 for z in dd)**.5]; n=E.loc[k,x].n.sum(); en=(E.loc[k,x].e**2).sum()**.5; er=np.sqrt(V**2+(D*dict(soft=.03,hard=.08)[x])**2+(B*.10)**2)
            f=(D-B)/n; ef=np.hypot(er/n,f*en/n); o.append(dict(obs=x+' '+pb,target=t,t='1-20',data=D,base=B,field=n,f=f,flo=f-ef,fhi=f+ef))
R=pd.DataFrame(o); R.to_csv(W+'link.csv',index=False); print(R.round(2).to_string(index=False))
# common f for no target
for pb in('nolead','lead'):
    for f in(1,2,3,4,5,6,8): print(pb,'f',f,'none soft/hard sim/data',*[f"{(R[(R.obs==x+' '+pb)&(R.target==t)].eval('(base+@f*field)/data').iloc[0]):.2f}" for t in('none','B4C','3He') for x in('soft','hard')],'| flash none',f"{R.iloc[0].base+f*R.iloc[0].field:.1f}/{R.iloc[0].data:.1f}",'dose near',28*f)
f,a=plt.subplots(figsize=(8.4,4)); lab=[];y=0
for ob,c in(('flash','#333333'),('soft nolead','#6aa6d8'),('hard nolead','#1f5fa0'),('soft lead','#e3a27a'),('hard lead','#b4501e')):
    for t in('none','B4C','3He'):
        r=R[(R.obs==ob)&(R.target==t)].iloc[0]; a.errorbar(r.f,y,xerr=[[max(r.f-r.flo,0)],[max(r.fhi-r.f,0)]],fmt='o',c=c,ms=5); lab.append(f"{ {'flash':'flash charge','soft nolead':'soft pulses, no lead','hard nolead':'hard pulses, no lead','soft lead':'soft pulses, lead','hard lead':'hard pulses, lead'}[ob]}, {t if t!='none' else 'no target'}"); y+=1
a.axvspan(.4,2,color='#d9ead3',zorder=0); a.text(.42,-.9,'dose within 2 x the measured one',fontsize=8,color='#38761d'); a.axvline(1,c='.6',lw=.8); a.set_yticks(range(y),lab,fontsize=8); a.invert_yaxis(); a.set(xscale='log',xlim=(.4,60),xlabel='factor f on the simulated field outside the beam that the data need'); f.tight_layout(); f.savefig(W+'fig_link.png',dpi=150)
