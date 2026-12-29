"""cut.py -- own version of the yield against the energy cut (late triggers 40-74 ms, cache40 + cos), per arm, with several plastic responses. Capsule 12B 'drawn', outside carbon by mass normalised to a share of the hardware triggers. -> cut_c1.csv, cutband.csv"""
import glob,json,numpy as np,pandas as pd
from ntof_calorimetry import scint_cal as S
X='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'; Y='/media/ucla/work/ntof_pass2/holistic2/yield/'; SP='/media/ucla/work/ntof_pass2/holistic4/spec/'; ST=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/escale/stage1.csv'); GM=ST[ST['sample'].isin(['Cs 0.48','Y 0.70','Y 1.61','H 1.99'])]
D=pd.read_parquet(Y+'cache40.parquet'); C=pd.read_parquet(Y+'cos.parquet'); J=json.load(open(Y+'expo.json')); fo=J['bunches']*34/J['cos_live_ms']; Q=J['Q']; TF=np.exp(-40/29.14)-np.exp(-74/29.14); G4=dict(D=0,B=1,A=2,C=3); GB=dict(A1=1.035,A2=.99,B1=1.005,B2=1.0225,C1=1.0125,C2=1.01,D1=.9875,D2=1.0225)
def kink(p): return lambda L:np.where(L<p.L0,p.k*L,p.k*(p.L0+(L-p.L0)/(1+p.c*np.maximum(L-p.L0,0))))
rep=S.P; ns=pd.read_csv('/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/escale/tables/plastic.csv').set_index('bar'); new=pd.read_csv(SP+'resp_2_K.csv').set_index('bar'); nob=pd.read_csv(SP+'resp_9_K.csv').set_index('bar')
g=np.linspace(0,60,12001); BARS=[a+b for a in 'ABCD' for b in '12']
CV={'old':({b:(lambda r:lambda L:r.k*L/(1+r.c*L))(ns.loc[b]) for b in BARS},{b:(ns.a[b],ns.b[b]) for b in BARS}),'new':({b:kink(new.loc[b]) for b in BARS},{b:(new.a[b],new.b[b]) for b in BARS}),'no12B, tracks width':({b:kink(nob.loc[b]) for b in BARS},{b:(new.a[b],new.b[b]) for b in BARS})}
srcw={b:np.sqrt((GM[(GM.bar==b)&GM['sample'].isin(['Cs 0.48','Y 0.70','Y 1.61'])].res**2).mean()) for b in BARS}; print('source widths',{b:round(v,3) for b,v in srcw.items()})
CV['no12B, old width']=(CV['no12B, tracks width'][0],CV['old'][1])
CV['no12B, source width a/sqrt(E) b=0']=(CV['no12B, tracks width'][0],{b:(srcw[b],0.) for b in BARS}) # res in stage1 = stochastic term a (light, b=0)
# own curves: straight gamma line for A; the others = gamma line x my rate-matched muon ratio (no wall condition), which uses no 12B and no fit of a shape
M=pd.read_parquet('mu_ev.parquet'); kg=GM.groupby('bar').k.mean(); 
def own():
    c={}; M['x']=M.mv*M.bar.map(GB)/M.bar.map(kg); lead=M.x>=M.other*M.bar.map(lambda b:GB[b[0]+str(3-int(b[1]))]/kg[b[0]+str(3-int(b[1]))]); q=M[lead]; Z={b:np.sort(q.x[q.bar==b].to_numpy())[::-1] for b in BARS}; rk=np.unique(np.geomspace(150,11500,40).astype(int)); ref=np.array([(Z['A1'][r]+Z['A2'][r])/2 for r in rk])[::-1]
    for b in BARS:
        if b[0]=='A': c[b]=(lambda k:lambda L:k*L)(kg[b]); continue
        r=np.array([Z[b][k] for k in rk])[::-1]/ref; s=np.polyfit(np.log(ref),r,3); lo=ref[0]; rr=lambda L,s=s,lo=lo:np.interp(L,[0,2,4.],[1,1,np.polyval(s,np.log(4.))])*(L<4)+np.polyval(s,np.log(np.maximum(L,4.)))*(L>=4); c[b]=(lambda k,rr:lambda L:k*np.asarray(L)*rr(np.minimum(np.asarray(L,float),24)))(kg[b],rr); print(b,'ratio at 4,5,6,7,8,10:',[round(float(rr(np.array(e))),3) for e in(4.,5,6,7,8,10)])
    return c
OW=own(); CV['own muon curve, source width']=(OW,CV['no12B, source width a/sqrt(E) b=0'][1]); CV['own muon curve, tracks width']=(OW,CV['new'][1])
def sim(tag):
    f=sorted(glob.glob(X+tag+'_[0-9]_arms.parquet')); return pd.concat([pd.read_parquet(x,columns=['arm','g0','g1','g2','g3','pL','pR']) for x in f]),sum(int(open(x.replace('_arms.parquet','_n.txt')).read()) for x in f)
T={t:sim(t) for t in('drawn','B2','plastic','liquid','lsvessel','wall','chamber')}; OUT=dict(plastic=9062.,liquid=19611.,lsvessel=7499.,wall=2266.,chamber=616.); CUT=('hw',3.3,4,5,6,7); BE=np.array([3.3,4,5,6,7,8.5]); R=[];BD=[]; K=6; WC={}
def wall(t,a):
    if (t,a) not in WC: x=T[t][0]; x=x[x.arm==G4[a]]; r=np.random.default_rng(11); WC[t,a]=(x[['pL','pR']].to_numpy(float),[np.stack([S.smear_wall_mV(x[f'g{i}'].to_numpy(float),f'{a}{i+1}',r)/S.edge(f'W{a}{i+1}') for i in range(4)],1).max(1) for _ in range(K)],r.normal(size=(K,len(x),2)))
    return WC[t,a]
for nm,(cv,wd) in CV.items():
    N={}
    for a in 'ABCD':
        i='ABCD'.index(a); b=(a+'1',a+'2'); d,c=D[D.arm==i],C[C.arm==i]; W=lambda q:(q[['s0','s1','s2','s3']].to_numpy()/[S.edge(f'W{a}{g+1}') for g in range(4)]).max(1); dw,cw=W(d),W(c); dp=d[['p1','p2']].to_numpy(); cp=c[['p1','p2']].to_numpy()*[GB[b[0]],GB[b[1]]]
        E=lambda p:np.stack([np.interp(p[:,j],cv[b[j]](g),g)/S.LE for j in(0,1)],1); De,Ce=E(dp),E(cp); he=[S.edge(x) for x in b]
        SM={}
        for t in T:
            P,wl,z=wall(t,a); SM[t]=[]
            for k in range(K): L=np.stack([S._pearson(P[:,j]*S.LE,z[k][:,j],*wd[b[j]]) for j in(0,1)],1); L[P<=0]=0; SM[t].append((L/S.LE,np.stack([cv[b[j]](L[:,j]) for j in(0,1)],1),wl[k]))
        for e in CUT:
            f=(lambda E_,p_,w:((p_>he).any(1)&(w>1)).sum()) if e=='hw' else (lambda E_,p_,w:(((E_>e)&(p_>he)).any(1)&(w>1.15)).sum())
            nd,nc=f(De,dp,dw),f(Ce,cp,cw); N[a,e]=((nd-fo*nc)/Q/TF,(nd+fo*fo*nc)**.5/Q/TF,{t:sum(f(*s) for s in SM[t])/K/T[t][1] for t in T})
    for case in('drawn','B2'):
        fs=.18*sum(N[a,'hw'][0] for a in 'ABCD')/sum(N[a,'hw'][2][t]*v for a in 'ABCD' for t,v in OUT.items())
        y={(a,e):(N[a,e][0]-fs*sum(N[a,e][2][t]*v for t,v in OUT.items()))/N[a,e][2][case] for a in 'ABCD' for e in CUT}; er={(a,e):N[a,e][1]/N[a,e][2][case] for a in 'ABCD' for e in CUT}
        for a in 'ABCD': R.append(dict(resp=nm,case=case,arm=a,hw=y[a,'hw'],**{str(e):y[a,e]/y[a,'hw'] for e in CUT[1:]},e6=er[a,6]/y[a,'hw']))
        m={e:np.mean([y[a,e] for a in 'ABCD']) for e in CUT}; R.append(dict(resp=nm,case=case,arm='all',hw=m['hw'],**{str(e):m[e]/m['hw'] for e in CUT[1:]},e6=np.sqrt(sum(er[a,6]**2 for a in 'ABCD'))/4/m['hw']))
R=pd.DataFrame(R); R.to_csv('cut_c1.csv',index=False); print(R[R.case=='drawn'].round(3).to_string()); print(R[(R.case=='B2')&(R.arm=='all')].round(3).to_string())
