"""fold.py -- plastic counts per capture for the right spectrum and for Geant4 11.2.1 (production) and 11.4.3; factors per element; totals for the three targets; reweighting table. -> factors.csv, reweight_capture.csv, totals.csv"""
from spectra import *; import pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import ll; from ll import smear
P=pd.read_csv(ll.H+'tables/plastic.csv').set_index('bar'); r=np.loadtxt(H+'resp.csv',delimiter=','); Eg=r[:,0]; R=r[:,1:]                         # deposit bins 0.1 MeV
ga=np.array([np.interp(m,Eg,np.arange(len(Eg)),left=0) for m in mid]); lo=np.minimum(ga.astype(int),len(Eg)-2); f=np.clip(ga-lo,0,1); D=np.arange(.05,13,.1)
RG=np.zeros((len(mid),R.shape[1]))
for i,m in enumerate(mid):                                                                                           # interpolate at equal deposit / photon energy
    for k,w in ((lo[i],1-f[i]),(lo[i]+1,f[i])):
        if m<.3: continue
        sc=m/Eg[k]; RG[i]+=w*np.interp(D/sc,D,R[k])/sc
# resolution, mean of the 8 bars
S=np.zeros((130,130)); 
for b in P.index:
    s=np.sqrt(P.a[b]**2*D+(P.b[b]*D)**2); S+=np.exp(-.5*((D[None]-D[:,None])/s[:,None])**2)/s[:,None]/(2*np.pi)**.5*.1/len(P)
mu=np.interp(mid,[.3,.5,1,1.5,2,3,4,5,6,8,10,12],[.107,.0871,.0637,.0519,.0448,.0365,.0319,.029,.0270,.0246,.0231,.0222]); VAR=dict(free=1.,after_40_g_cm2=np.exp(-40*mu))
W=dict(soft=(1,1.75),hard=(3,7)); win={k:(D>a)&(D<b) for k,(a,b) in W.items()}
def cnt(h,v='free',sm=True): d=(h*VAR[v])@RG; return d@S if sm else d
def right(z):
    c=natural(z,CG); e=natural(z,endf_iso); 
    if z==82: return e[0],e[0],'ENDF'
    return c[0],(e[0] if e else None),'CapGam'
rows=[]; RW=[]
for z in SY:
    g2,i2=g4('/media/ucla/work/ntof_pass2/holistic3/xs/cap/spectra_g4/o112',z); g3,i3=g4('/media/ucla/work/ntof_pass2/holistic3/xs/cap/spectra_g4/o114',z); ha,hb,src=right(z); c=natural(z,CG); q=(ha*mid).sum()/(c if z!=82 else natural(z,endf_iso))[1]; o=dict(Z=z,el=SY[z],source=src,sum_over_Q=q,sumQ_1121=i2['sum']/c[3],sumQ_1143=i3['sum']/c[3])
    for w in W:
        a,g,n=[cnt(h)[win[w]].sum() for h in(ha,g2,g3)]; o[f'{w}_right_per1e3']=a*1e3; o[f'{w}_1121_per1e3']=g*1e3; o[f'F_{w}']=a/g; o[f'F_{w}_1143']=a/n; o[f'F_{w}_scaledQ']=a/g/q; o[f'F_{w}_endf']=cnt(hb)[win[w]].sum()/g if hb is not None else np.nan; o[f'F_{w}_deep']=cnt(ha,'after_40_g_cm2')[win[w]].sum()/cnt(g2,'after_40_g_cm2')[win[w]].sum()
    rows.append(o); da,dg=cnt(ha,sm=False),cnt(g2,sm=False)
    for k in range(0,24): a,b=da[5*k:5*k+5].sum(),dg[5*k:5*k+5].sum(); RW.append(dict(Z=z,el=SY[z],Edep_lo=k*.5,Edep_hi=k*.5+.5,right_per_capture=a,g4_1121_per_capture=b,weight=1. if z in(1,13,82) else a/b if b>2e-4 else np.nan))
T=pd.DataFrame(rows); T.to_csv(H+'factors.csv',index=False); pd.DataFrame(RW).to_csv(H+'reweight_capture.csv',index=False); pd.set_option('display.width',250); print(T.drop(columns=['Z']).round(2).to_string())
G=pd.read_csv(H+'counts_G4.csv'); G=G[G.kind=='cap']; CP=pd.read_csv(H+'captures.csv').set_index(['set','Z'])['all']; F_=T.set_index('Z'); DATA=dict(jn=(495,265),b4h=(892,388),w20=(3111,1148)); NEED=dict(jn=(1.33,2.02),b4h=(1.51,2.49),w20=(1.23,2.25)); NM=dict(jn='no target',b4h='B4C',w20='3He 2.0 mm'); tot=[]
print('check of the folding: hard/soft ratio per element, room simulation (3He) against response folded with 11.2.1 (free, deep)')
for z in (13,14,26,29,6,7,19,20,1): 
    g=G[(G.set=='w20')&(G.Z==z)].iloc[0]; h=g4('/media/ucla/work/ntof_pass2/holistic3/xs/cap/spectra_g4/o112',z)[0] if z!=13 else g4('/media/ucla/work/ntof_pass2/holistic3/xs/cap/spectra_g4/o112',13)[0]; print('  ',SY[z],round(g.hard/max(g.soft,.01),2),[round(cnt(h,v)[win['hard']].sum()/cnt(h,v)[win['soft']].sum(),2) for v in VAR])
for s in DATA:
    g=G[G.set==s].set_index('Z'); g=g[g.index.isin(F_.index)]
    for j,w in enumerate(W):
        o=dict(target=NM[s],window=w,G4=g[w].sum(),data=DATA[s][j],needed=NEED[s][j])
        for t,c in (('corrected',f'F_{w}'),('scaledQ',f'F_{w}_scaledQ'),('endf',f'F_{w}_endf'),('deep',f'F_{w}_deep')): x=F_[c].reindex(g.index).fillna(F_[f'F_{w}']); x[g.index.isin([1,13,82])]=1.; o[t]=(g[w]*x).sum()/g[w].sum()
        nh=g.index!=1; fx=F_[f'F_{w}'].reindex(g.index).copy(); fx[fx.index.isin([1,13,82])]=1.; o['nonH_factor']=(g[w][nh]*fx[nh]).sum()/g[w][nh].sum(); sw=(F_[f'F_{w}']/F_[f'F_{w}_1143']).reindex(g.index).copy(); sw[(sw.index==1)|(sw.index==13)]=1.; o['if_1143_used']=(g[w]*sw).sum()/g[w].sum(); o['left']=o['needed']/o['corrected']; o['by_element']=' '.join(f"{SY[z]}{(g[w][z]*(fx[z]-1)):+.0f}" for z in g.index[np.argsort(-abs(g[w]*(fx-1)).to_numpy())][:6]); tot.append(o)
O=pd.DataFrame(tot); O.to_csv(H+'totals.csv',index=False); print(O.round(2).to_string())
