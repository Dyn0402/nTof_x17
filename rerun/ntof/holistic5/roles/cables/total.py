"""total.py -- chlorine and small-metal inventory x captures per kg x pulses per capture -> inventory.csv, result.csv, small.csv, fig_cables.png. Run after places.py."""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
PER=('none','B4C','3He'); PL=pd.read_csv('places.csv').set_index('run'); v=pd.read_csv('vol.csv'); v['fam']=np.where(v.root.str.contains('cab_sig')|v.fam.str.startswith('sig'),v.fam,v.fam)
SG={'Cl':33.5/35.45,'Cu':3.78/63.55,'Fe':2.56/55.85,'Ni':4.49/58.69,'Cr':3.05/52.,'Mn':13.3/54.94,'Ti':6.09/47.87,'Br':6.9/79.9,'Zn':1.11/65.4}
RH={'Cl':72.6,'Cu':68.7,'Fe':70.,'Ni':60.,'Cr':54.6,'Mn':77.2,'Ti':73.8,'Br':50.,'Zn':65.}      # hard per 1e3 captures at the bars (xs factors.csv); Br, Zn assumed
def fam(keys,p):
    q=v[(v.per==p)&v.fam.apply(lambda f:any(k in f for k in keys))&(v.k15>0)]
    return q.Cu.sum()/q.kg.sum()/(.44*SG['Cu'])*SG['Cl'] if len(q) else 0.
# captures per kg of chlorine; plastic volumes from hydrogen captures (cap_*.json; .085 H by mass)
hH=.085/1.008*.3326; pl=lambda h:h/hH*SG['Cl']
C=dict(wrap=dict(none=pl(255/.62),B4C=pl(288/.62),**{'3He':pl(1317/.62)}),flare=dict(none=pl(232),B4C=pl(262),**{'3He':pl(1176)}))
for k,ks in dict(sipm=['sipm wire'],sig=['cab_sig_A','cab_sig_B','cab_sig_C','cab_sig_D','cab_sig_east'],stand=['cab_sig_stand','cab_sig_west','cab_sig_rack'],patch=['cab_sig_patch','cab_sig_north'],ribbon=['ribbon'],gas=['gas tube'],net=['network','cab_rack_coil'],mains=['mains'],earth=['earth']).items(): C[k]={p:fam(ks,p) for p in PER}
Q=dict(wrap='wrap_%s',flare='tap_%s',sipm='wrap_%s',sig='sig_%s',stand='far_%s',patch='far_%s',ribbon='rib_%s',gas='rib_%s',net='far_%s',mains='far_%s',earth='sig_%s',card='card_%s')
def rate(pl_,p):                                                        # hard per capture; missing period -> 3He run of the place
    r=Q[pl_]%p; r=r if r in PL.index else Q[pl_]%'3He'; return PL.loc[r]
# item, place, kg Cl low/best/high, later periods only?, status
I=[('Tasker C3025 supply cables of the SiPM boards, 24 (8-48) m','sig',.07,.21,.45,0,'type read on photo; PVC from sister types; length inferred'),
('black tape on the edges of the four SiPM walls','wrap',0.,.10,.30,0,'seen on photo; PVC inferred from the look'),
('black tape on the light guides and necks of the 8 paddles','flare',0.,.06,.20,0,'seen on photo; PVC inferred from the look'),
('black leads of the liquid PMTs, banana leads, cable markers','sig',0.,.03,.10,0,'seen on photo; material assumed'),
('DREAM ribbon cables, 64','ribbon',0.,0.,.05,0,'blue: Samtec label (HDR-...) on photo of 12 May, FEP and THV; grey: woven textile sleeve on photo of 15 May'),
('blue leads of the SiPMs','sipm',0.,0.,.05,0,'material unknown'),
('brown signal coax, arms and east','sig',0.,0.,.14,0,'CERN type, halogen-free by rule; not read'),
('brown signal coax, patch, rack and stand','patch',0.,0.,.43,1,'CERN type, halogen-free by rule; not read'),
('red high-voltage cables','sig',0.,0.,0.,0,'documented without halogen (Prysmian CEH50, CBH50)'),
('gas tubes','gas',0.,0.,.08,0,'material unknown; PU or PE usual with push-in fittings'),
('network cables at the rack','net',0.,.05,.35,0,'material unknown'),
('mains cables','mains',0.,.08,.16,1,'material unknown; far away'),
('earth wire insulation','earth',0.,.01,.02,0,'assumed PVC'),
('chlorine in epoxy and flux','ribbon',.001,.003,.01,0,'assumed .1 % of 2.9 kg FR4')]
LK=dict(none=(75,110),B4C=(168,203),**{'3He':(589,610)}); C['card']=C['ribbon']; rng=np.random.default_rng(5); O=[]; RS=[]; MC={}
for p in PER:
    tot=0; mc=np.zeros(20000); lo=hi=soft=0; oth=same=P=0
    for n,pc,a,b,c,late,st in I:
        z=0. if late and p=='none' else 1.; r=rate(pc,p); k=C[pc][p]*r.hard/1e3*z; O.append(dict(item=n,place=pc,per=p,kg_low=a*z,kg=b*z,kg_high=c*z,cap_per_kg=C[pc][p],hard_per_1e3=r.hard,hard_low=a*k,hard=b*k,hard_high=c*k,status=st))
        tot+=b*k; lo+=a*k; hi+=c*k; soft+=b*k*r.soft_hard; oth+=b*k*r.other; same+=b*k*r.same; P+=b*k*r.P
        mc+=k*(rng.triangular(a,b,c,20000) if c>a else a)
    MC[p]=mc; q=np.quantile(mc,[.025,.5,.975]); RS.append(dict(per=p,hard_best=tot,hard_all_low=lo,hard_all_high=hi,mc2=q[0],mc50=q[1],mc97=q[2],soft=soft,P=P/tot,same=same/tot,other=oth/tot,share_lead=tot/LK[p][0],share_nolead=tot/LK[p][1],hi_share_lead=q[2]/LK[p][0],hi_share_nolead=q[2]/LK[p][1],need_kg_wrap=LK[p][0]/(C['wrap'][p]*rate('wrap',p).hard/1e3),need_kg_flare=LK[p][0]/(C['flare'][p]*rate('flare',p).hard/1e3),need_kg_sig=LK[p][0]/(C['sig'][p]*rate('sig',p).hard/1e3),need_kg_ribbon=LK[p][0]/(C['ribbon'][p]*rate('ribbon',p).hard/1e3),all_ribbon_PVC=.5*C['ribbon'][p]*rate('ribbon',p).hard/1e3))
O=pd.DataFrame(O); RS=pd.DataFrame(RS); O.to_csv('inventory.csv',index=False); RS.to_csv('result.csv',index=False)
print(O.pivot(index='item',columns='per',values=['hard_low','hard','hard_high']).round(1).to_string()); print(RS.round(3).T.to_string()); print(pd.DataFrame(C).round(0).to_string())
# small parts of other elements: kg extra over the model
S=[('brass of LEMO/BNC/SHV plugs and board sockets, Cu','Cu','sig',.2,.6,1.5,'counted roughly on photo (~200 plugs of 5 g), not in the model'),('same, Zn','Zn','sig',.13,.4,1.,'as above'),('nickel plating of connectors','Ni','sig',.005,.02,.05,'assumed 2 %'),
('mu-metal instead of steel for 8 PMT shields, Ni','Ni','flare',0.,.1,.2,'shields assumed in the model as .25 kg steel'),('Br missing in the FR4 of boards and field cages','Br','ribbon',.02,.05,.08,'set-up FR4 has no Br; .85 kg'),('Cu layers of the 16 M1 cards and 12 INFN boards (model has 2 % Cu)','Cu','card',0.,.15,.25,'four or two full layers of 35 um at most; assumed'),('Ti (white pigment)','Ti','sig',0.,.01,.05,'assumed'),('Mn, Cr, Ni in screws and springs','Cr','wrap',0.,.03,.1,'assumed'),('Mn in the same','Mn','wrap',0.,.002,.01,'assumed'),
('Cu in cables <1.5 m, +-50 % of ribbons and +-40 % of the others','Cu','sum',-1.,0.,1.,'mass of the model')]
T=[]
for n,e,pc,a,b,c,st in S:
    for p in PER:
        if pc=='sum':
            q=v[(v.per==p)&(v.k15>0)&(v.fam!='trays, basket')]; rb=q[q.fam=='ribbon'].Cu.sum()*rate('ribbon',p).hard; ot=(q[q.fam!='ribbon'].Cu*q[q.fam!='ribbon'].k15/q[q.fam!='ribbon'].kg).sum()*rate('stand',p).hard; f=RH['Cu']/RH['Cl']/1e3; s=np.hypot(.5*rb,.4*ot)*f; T.append(dict(item=n,per=p,low=-s,best=0.,high=s,status=st+f'; model gives {(rb+ot)*f:.0f}')); continue
        k=C[pc][p]/SG['Cl']*SG[e]*rate(pc,p).hard/1e3*RH[e]/RH['Fe' if pc=='card' else 'Cl']; T.append(dict(item=n,per=p,low=a*k,best=b*k,high=c*k,status=st))
T=pd.DataFrame(T); T.to_csv('small.csv',index=False); print(T.groupby('per')[['low','best','high']].sum().round(1).to_string(),'quadrature of highs',{p:round(float((T[T.per==p].high**2).sum()**.5),1) for p in PER}); print(T.pivot(index='item',columns='per',values=['low','best','high']).round(1).to_string()); print(T.status[T.item.str.startswith('Cu in')].tolist())
fg,ax=plt.subplots(1,2,figsize=(11,4.4),gridspec_kw=dict(width_ratios=[1.7,1])); d=O[(O.per=='3He')&(O.hard_high>0)].iloc[::-1]; y=np.arange(len(d)); ax[0].hlines(y,d.hard_low,d.hard_high,color='#2c7fb8',lw=2); ax[0].plot(d.hard,y,'o',color='#d95f02'); ax[0].set_yticks(y,[i[:58] for i in d['item']],fontsize=8); ax[0].set_xlabel('hard pulses per 7e12 protons, ³He'); ax[0].grid(axis='x',alpha=.3)
x=np.arange(3); ax[1].bar(x,[LK[p][0] for p in PER],color='#dddddd',label='missing (lead in the pipe)'); ax[1].bar(x,RS.hard_best,color='#d95f02',width=.5,label='chlorine, best'); ax[1].errorbar(x,RS.hard_best,yerr=[[O[(O.per==p)&O['item'].str.startswith('black tape')].hard.sum() for p in PER],RS.mc97-RS.hard_best],fmt='none',color='k',capsize=4,label='range: tape without Cl ... upper value'); ax[1].set_xticks(x,['no target','B₄C','³He']); ax[1].set_ylabel('hard pulses per 7e12 protons'); ax[1].set_ylim(0,760); ax[1].legend(loc='upper left',frameon=False,fontsize=8); fg.tight_layout(); fg.savefig('fig_cables.png',dpi=150)
# scenarios: tape without chlorine; every cable jacket PVC (.28 of the mass, .31 Cl; the hard role used .43)
PF={'ribbon':'ribbon','gas tube':'ribbon','sipm wire':'sig','red HV near':'sig','red HV far':'patch','house coax':'patch','network':'patch','mains':'patch','earth':'sig','sensor':'patch','trays, basket':'patch'}
for p in PER:
    q=v[v.per==p]; s=sum(r.Cu/(.44*SG['Cu'])*SG['Cl']*.28*rate(PF.get(r.fam,'sig' if any(k in r.fam for k in('_A','_B','_C','_D','east')) else 'patch'),p).hard/1e3 for r in q.itertuples()); d=O[(O.per==p)&O['item'].str.startswith('black tape')]
    print(p,'every jacket PVC, Cl .43 / .31 of the jacket: %.0f / %.0f pulses'%(.43*s,.31*s),'| tape not PVC: best %.0f, sum of highs %.0f'%(RS[RS.per==p].hard_best.iloc[0]-d.hard.sum(),RS[RS.per==p].hard_all_high.iloc[0]-d.hard_high.sum()))
