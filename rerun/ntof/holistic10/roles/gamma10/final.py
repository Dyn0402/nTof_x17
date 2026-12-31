"""final: hard pulses of ROOM1231 with the measured spectra. Factor per element = measured / Geant4 11.4 on the same flat-photon histories (all three targets pooled for rare elements), Al and H factor 1; applied to raw clusters whatever their deposit.
-> factors.csv, m_direct.csv (same rows as refroom10/m4.csv), hard_time.csv, final.json"""
import json; from flat import *; import src
exec(open('/media/ucla/work/ntof_pass2/holistic10/refroom10/m4.py').read().split("D={(l,s)")[0].split("G='DBAC'")[0]); G='DBAC'; NR=8
s_=open('/media/ucla/work/ntof_pass2/holistic10/refroom10/m4.py').read(); a_=s_.index('def run('); exec(s_[a_:s_.index("D={(l,s)")].rsplit('\nD={',1)[0].replace("dict(Z=Z[k],","dict(Z=Z[k],reg=x['reg'][q][k],")); g=np.random.default_rng(4); n=g.normal
BIG=[29,26,14,7,6,19,20,25]; NB=80; FR={t:frame(t) for t in('3he','none','b4c')}
def fac(d,s,nb=NB):                                             # factor per Z and its bootstrap over capture points
    u,j=np.unique(d.pt,return_inverse=True); r=np.random.default_rng(1); o=[]
    for b in range(nb+1): c=np.ones(len(d)) if b==0 else np.bincount(r.integers(0,len(u),len(u)),minlength=len(u))[j]; q=d[[s,'G']].mul(c,axis=0).groupby(d.Z).sum(); o.append((q[s]/q.G).replace([np.inf,-np.inf],np.nan))
    return pd.DataFrame(o).reset_index(drop=True)
CL=lambda r:np.where(r<=5,0,np.where(r==6,1,2)); allf=pd.concat([d.assign(pt=d.pt+i*10**7) for i,d in enumerate(FR.values())]); hal=frame('none',True); print('pulses',{t:len(d)//NR for t,d in FR.items()},'halo',len(hal)//NR)
for d in(allf,hal): d['ZR']=d.Z
def pooled(d,s): return {c:fac(d[CL(d.reg)==c],s) for c in(0,1,2)}
KEY=dict(none='none',B4C='b4c',**{'3He':'3he'},E_none='none',E_3He='3he',E_nopb='none')
FB={s:pooled(allf,s) for s in C8[1:]}; FH={s:pooled(hal,s) for s in C8[1:]}; FA={s:fac(allf,s) for s in C8[1:]}
def wfac(k,s,b,Z,reg):                            # factor for clusters: element x place, pooled over targets; halo sets: floor and hall from halo points; rare cases: element only
    A=FA[s].iloc[b]; o=pd.Series(1.,index=Z.index)
    for c in(0,1,2):
        q=(FH if k[:2]=='E_' and c>0 else FB)[s][c].iloc[b]; n_=cnt_['h' if k[:2]=='E_' and c>0 else 'b'][c]; m=CL(reg)==c; v=Z[m].map(lambda z:1. if z in(0,1,13) else (q.get(z,np.nan) if n_.get(z,0)>=30*NR else np.nan)); v=v.fillna(Z[m].map(A)).fillna(1.); o[m]=v
    return o
cnt_=dict(b={c:allf[CL(allf.reg)==c].Z.value_counts() for c in(0,1,2)},h={c:hal[CL(hal.reg)==c].Z.value_counts() for c in(0,1,2)})
R4=pd.read_csv('/media/ucla/work/ntof_pass2/holistic10/refroom10/m4.csv',index_col=0)
FN={'none':'new_none_171','B4C':'new_B4C_224','3He':'new_3He_141','E_none':'new_E_none_42','E_3He':'new_E_3He_24','E_nopb':'new_E_nopb_28'}; D={k:run(v+'.npz','pre' if k in('3He','B4C','E_3He') else 'none') for k,v in FN.items()}; res={}; tot={}; el_={}
for k,d in D.items():
    h=d[d.hard]; w=h.w*wfac(k,'M',0,h.Z,h.reg); res[k]=[h.w.sum(),(h.w*h.l2).sum(),w.sum(),(w**2).sum()*NR,w[h.Z==13].sum(),w[h.Z==1].sum()]+[w[(h.t>=a)&(h.t<b)].sum() for a,b in((1.008,3.6),(3.6,7),(7,20))]
    hz=h.groupby(['Z','reg']).w.sum().reset_index(); tot[k]={s:[(hz.w*wfac(k,s,b,hz.Z,hz.reg)).sum() for b in range(NB+1)] for s in C8[1:]}; tot[k]['G']=[hz.w.sum()]*(NB+1); el_[k]={s:(hz.w*wfac(k,s,0,hz.Z,hz.reg)).groupby(hz.Z).sum() for s in C8[1:]}|dict(G=hz.groupby('Z').w.sum())
M_=pd.DataFrame(res,index=['hard no weight','hard w(11.2.1)','hard measured','var','Al','H','1-3.6','3.6-7','7-20']); M_.to_csv('m_direct.csv'); print(M_.round(1).to_string())
DATA=dict(none=273.68,B4C=399.86,**{'3He':1210.74}); O={}
for p,dd in DATA.items():
    e='E_3He' if p=='3He' else 'E_none'; c={s:np.array(tot[p][s])+np.array(tot[e][s]) for s in C8}; v=(M_[p]['var']+M_[e]['var'])**.5; sf=c['M'][1:].std(); x=c['M'][0]; print(p,'Geant4 hard:',{s:round(float(c[s][0]),1) for s in C8},'data/G4',{s:round(dd/float(c[s][0]),2) for s in C8},'| measured %.1f +- %.1f (runs) +- %.1f (factors)'%(x,v,sf),'without lead %.2f'%(dd/(M_[p]['hard measured']+M_['E_nopb']['hard measured']))); O[p]=dict(g4={s:float(c[s][0]) for s in C8},stat=v,fac=sf,nolead=dd/(M_[p]['hard measured']+M_['E_nopb']['hard measured']))
import pickle; pickle.dump(tot,open("tot.pkl","wb"))
json.dump(O,open('final.json','w'),indent=1)
T=[1.008,1.6,2.5,3.6,5,7,9,11,14,20]; o=np.load('/media/ucla/work/ntof_pass2/holistic8/soft/obs.npz'); L=[str(x) for x in o['LAB']]; j=[L.index('P3-5'),L.index('P5-7')]; Q=[]
for p in DATA:
    gg=v=0
    for k in(p,'E_3He' if p=='3He' else 'E_none'): d=D[k]; d=d[d.hard]; w=d.w*wfac(k,'M',0,d.Z,d.reg); gg=gg+np.histogram(d.t,T,weights=w)[0]; v=v+np.histogram(d.t,T,weights=w*w)[0]*NR
    d=o['d_'+p][:,j].sum(1); dv=o['v_'+p][:,j].sum(1); r=d/gg; print(p,gg.sum(),d.sum()/gg.sum(),r.round(2))
    for k in range(9): Q.append(dict(target=p,lo=T[k],hi=T[k+1],x=(T[k]*T[k+1])**.5,data=d[k],g4=gg[k],ratio=r[k],err=r[k]*(dv[k]/d[k]**2+v[k]/gg[k]**2)**.5))
pd.DataFrame(Q).to_csv('hard_time.csv',index=False)
X=pd.concat({p:pd.DataFrame({s:el_[p][s].add(el_['E_3He' if p=='3He' else 'E_none'][s],fill_value=0) for s in C8}) for p in DATA}); X.columns=['G4 11.4 raw','G4 11.2.1 raw','measured','EGAF','ENDF','11.4 x lu114','11.2.1 x its table']; X.index.names=['target','Z']; X.round(3).to_csv('elements.csv'); 
for p in DATA: print(p); print(X.loc[p].sort_values('measured',ascending=False).head(13).round(1).to_string())
rows=[dict(place=['set-up','floor','hall'][c],Z=z,pulses=int(cnt_['b'][c].get(z,0)//NR),factor=FB['M'][c][z].iloc[0],err=FB['M'][c][z].iloc[1:].std(),lu114=FB['Gt'][c][z].iloc[0],EGAF=FB['E'][c][z].iloc[0],ENDF=FB['N'][c][z].iloc[0]) for c in(0,1,2) for z in(29,26,14,7,6,19,20,25,24,11) if z in FB['M'][c]]; Y=pd.DataFrame(rows); Y.to_csv('factors.csv',index=False); print(Y.round(2).to_string(index=False))
