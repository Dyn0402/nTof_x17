"""pwall_fit.py [old|new] -- share of the hardware-edge triggers from 12B outside the capsule that P(wall | plastic 3-9 MeV) of the 12B part (pwall_data.csv) asks for. Classes: role second's runs WITHOUT wall condition and without the sheet (second/wall/sim/*n). Compositions: even field (carbon), halo+scattered (halo.csv), far-track fit, each place alone. -> pwall_fit.csv"""
import sys,os,numpy as np,pandas as pd; from ntof_calorimetry import scint_cal as S
SC=sys.argv[1]; W='/media/ucla/work/ntof_pass2/holistic3/'; O=W+'xs/nosheet/'; NEW=pd.read_csv(O+'escale/tables/plastic.csv').set_index('bar') if SC=='new' else None
if SC=='new': S.P=NEW
L={0:'D',1:'B',2:'A',3:'C'}; TG=dict(caps=['c0n','c1n'],plastic=['pl0n'],liquid=['liq0n'],lsvessel=['ves0n'],wall=['wall0n'],chamber=['cham0n']); Q={}
for c,tt in TG.items():
    N=0;D=[]
    for i,t in enumerate(tt):
        f=W+f'second/wall/sim/{t}'
        if os.path.exists(f+'_skim.csv') and os.path.exists(f+'_arms.parquet'): N+=pd.read_csv(f+'_skim.csv').events[0]; D.append(pd.read_parquet(f+'_arms.parquet'))
    d=pd.concat(D)
    for a,l in L.items():
        x=d[d.arm==a]; r=np.random.default_rng(3); p=np.stack([S.smear_mV(x[k].to_numpy(float),f'{l}{i+1}',r) for i,k in enumerate(('pL','pR'))],1); E=np.stack([S.plastic_MeV(p[:,i],f'{l}{i+1}')[0] for i in(0,1)],1).max(1); g=np.stack([S.smear_wall_mV(x[f'g{i}'].to_numpy(float),f'{l}{i+1}',r) for i in range(4)],1); hit=(g>[S.edge(f'W{l}{i+1}') for i in range(4)]).any(1); hw=hit&(p>[S.edge(l+'1'),S.edge(l+'2')]).any(1); m=(E>=3)&(E<9); Q[c,l]=np.array([hw.sum(),m.sum(),(m&hit).sum()])/N
OUT=[c for c in TG if c!='caps']; H=pd.read_csv(O+'halo.csv'); H=H[H.source=='floor field'].set_index('cls'); CG=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/geant/field/production.csv').set_index('cls').carbon_g
ff=O+('far/fit_ns.csv' if os.path.exists(O+'far/fit_ns.csv') else 'far/fit_ws.csv'); FF=pd.read_csv(ff).set_index('src').decays; W_={'even field':{c:CG[c] for c in OUT},'halo + scattered':{c:H.total[c] for c in OUT},'far-track fit':{c:FF.get(c,0.) for c in OUT},**{c+' only':{k:float(k==c) for k in OUT} for c in OUT}}
D=pd.read_csv(O+'pwall_data.csv'); D=D[(D.E=='3-9')]; R=[]
for n,w in W_.items():
    for arm in list('ABCD')+['all']:
        ls=list(L.values()) if arm=='all' else [arm]; C=sum(Q['caps',l] for l in ls); X=sum(w[c]*Q[c,l] for c in OUT for l in ls)
        if X[0]<=0: continue
        o=dict(comp=n,arm=arm,P_caps=C[2]/C[1],P_out=X[2]/X[1],n39_per_hw_out=X[1]/X[0],n39_per_hw_caps=C[1]/C[0]); d=D[D.arm==arm].set_index(['t0','model'])
        for tag,k in(('raw',(45,'none')),('const',(45,'const')),('t25',(25,'const+tail')),('t30',(30,'const+tail'))):
            P=d.P[k]; s=(C[2]-P*C[1])/(P*X[1]-X[2]); dd=1e-3; P2=P+dd; s2=(C[2]-P2*C[1])/(P2*X[1]-X[2]); sh=lambda s:s*X[0]/(C[0]+s*X[0]); o['share_'+tag]=sh(s); o['e_'+tag]=abs(sh(s2)-sh(s))/dd*d.e[k]; o['per100_plastic_'+tag]=100*s*w['plastic']
        R.append(o)
R=pd.DataFrame(R); R.to_csv(O+f'pwall_fit_{SC}.csv',index=False); print(ff); print(R.round(3).to_string())
