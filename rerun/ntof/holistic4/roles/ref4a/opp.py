"""opp.py -- opposite and adjacent arms, own version from the full pulse trees (no DREAM trigger): tag arm X fires (wall and plastic above the edges), arm Y has a plastic of 3-9 MeV within 45 ns; is there a wall pulse in Y (+-45 ns)? Accidentals from +-1.7 us shifts, cosmics from the beam-off trees. Geant4 with ALL 12B places, the capsule included. Also the number of such pairs, which gives the inner share by itself. -> opp.csv"""
import glob,os,numpy as np,pandas as pd,uproot
from ntof_calorimetry import scint_cal as S
new=pd.read_csv('../spec/resp_2_K.csv').set_index('bar'); g=np.linspace(0,60,12001); BARS=[a+b for a in 'ABCD' for b in '12']
cv={b:(lambda p:np.where(g<p.L0,p.k*g,p.k*(p.L0+(g-p.L0)/(1+p.c*np.maximum(g-p.L0,0)))))(new.loc[b]) for b in BARS}; iE=lambda m,b:np.interp(m,cv[b],g)/S.LE; EDW={a:np.array([S.edge(f'W{a}{i}') for i in(1,2,3,4)]) for a in 'ABCD'}
def big(T,x,w):
    ks,mv=T; lo=np.searchsorted(ks,x-w); hi=np.searchsorted(ks,x+w); o=np.zeros(len(x))
    for z in range(6): ok=lo+z<hi; j=np.minimum(lo+z,len(ks)-1); m=ok&(mv[j]>o); o[m]=mv[j][m]
    return o
def arm(T,a,x,w=45):   # wall ratio, plastic hw ratio, energy of arm a near times x
    p=[big(T[a,'P',b],x,w) for b in(1,2)]; W=np.stack([(lambda u,v:np.where((u>0)&(v>0),u+v,0))(big(T[a,'W',2*i+1],x,w),big(T[a,'W',2*i+2],x,w)) for i in range(4)],1)/EDW[a]
    return W.max(1),np.maximum(p[0]/S.edge(a+'1'),p[1]/S.edge(a+'2')),np.maximum(iE(p[0],a+'1'),iE(p[1],a+'2'))
def pairs(T,shift=0.):
    o=[]
    for X in 'ABCD':
        k=np.sort(np.concatenate([T[X,'P',b][0][T[X,'P',b][1]>S.edge(f'{X}{b}')] for b in(1,2)])); k=k[np.r_[True,np.diff(k)>60]] ; w,p,e=arm(T,X,k); k=k[(w>1)&(p>1)]
        for Y in 'ABCD':
            if Y!=X: wy,py,ey=arm(T,Y,k+shift); m=(ey>=3)&(ey<9); o.append((X,Y,len(k),m.sum(),(m&(wy>1)).sum()))
    return pd.DataFrame(o,columns=['X','Y','tag','n','h'])
if not os.path.exists('opp_data.csv'):
    H='/media/ucla/work/ntof_pass2/holistic/trigger/pulses/'; A=[];Bc=[];Cc=[]; Q=nb=0
    for f in sorted(f for f in glob.glob(H+'run_*.parquet') if 'bunches' not in f):
        b=pd.read_parquet(f.replace('.parquet','.bunches.parquet')); d=pd.read_parquet(f); d=d[d.bunch.isin(b.bunch)&(d.t_ns>3.4e7)&(d.t_ns<7.9e7)]; Q+=b.intensity_e10.sum()/700; nb+=len(b); k=(d.bunch-d.bunch.min()).astype('f8')*1e9+d.t_ns; T={}
        for (de,dn),q in d.assign(k=k).groupby(['det','detn']): q=q.sort_values('k'); T['ABCD'[de%4],'WP'[de//4],dn]=(q.k.to_numpy(),q.mV.to_numpy(float))
        A.append(pairs(T)); Bc.append(pairs(T,1700.)); Bc.append(pairs(T,-1700.))
    s=lambda L:pd.concat(L).groupby(['X','Y'])[['tag','n','h']].sum(); D=s(A); z=s(Bc); D['an'],D['ah']=z.n/2,z.h/2
    for F in sorted(glob.glob('/media/dylan/data/x17/beam_july/ntof_data/run*.parts/*.root')):
        u=uproot.open(F); T={}
        for a in 'ABCD':
            for d,c in(('WAL','W'),('PSS','P')):
                x=u[d+a].arrays(['BunchNumber','detn','tof','amp'],library='np'); k=x['BunchNumber'].astype(float)*1e9+x['tof']; o=np.argsort(k)
                for n in range(1,9 if c=='W' else 3): m=x['detn'][o]==n; T[a,c,n]=(k[o][m],x['amp'][o][m]*.0306) if m.any() else (np.array([0.]),np.array([0.]))
        Cc.append(pairs(T))
    z=s(Cc); f=nb*.045/(35355*.0785); D['cn'],D['ch'],D['ctag']=z.n*f,z.h*f,z.tag*f; D['f']=f; D['Q']=Q; D.to_csv('opp_data.csv')
D=pd.read_csv('opp_data.csv').set_index(['X','Y']); TF=np.exp(-34/29.14)-np.exp(-79/29.14)
X_='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'; G4=dict(D=0,B=1,A=2,C=3); O=[]
for c in('drawn','plastic','liquid','lsvessel','wall','chamber'):
    for f in sorted(glob.glob(X_+c+'_[0-9]_arms.parquet')):
        t=pd.read_parquet(f,columns=['event','arm','g0','g1','g2','g3','pL','pR']); N=int(open(f.replace('_arms.parquet','_n.txt')).read()); r=np.random.default_rng(8)
        for _ in range(4):
            F={}
            for a,i in G4.items():
                x=t[t.arm==i]; p=[np.where(x[k]>0,np.interp(S._pearson(x[k].to_numpy(float)*S.LE,r.normal(size=len(x)),new.a[f'{a}{j+1}'],new.b[f'{a}{j+1}']),g,cv[f'{a}{j+1}']),0) for j,k in enumerate(('pL','pR'))]; w=np.stack([S.smear_wall_mV(x[f'g{q}'].to_numpy(float),f'{a}{q+1}',r) for q in range(4)],1)/EDW[a]
                F[a]=pd.DataFrame(dict(event=x.event.to_numpy(),w=w.max(1),p=np.maximum(p[0]/S.edge(a+'1'),p[1]/S.edge(a+'2')),e=np.maximum(iE(p[0],a+'1'),iE(p[1],a+'2'))))
            for X in 'ABCD':
                T=F[X][(F[X].w>1)&(F[X].p>1)][['event']]
                for Y in 'ABCD':
                    if Y!=X: q=T.merge(F[Y][(F[Y].e>=3)&(F[Y].e<9)],on='event'); O.append((c,X,Y,N/4,len(T)/4,len(q)/4,(q.w>1).sum()/4))
O=pd.DataFrame(O,columns=['c','X','Y','N','tag','n','h']).groupby(['c','X','Y']).sum(); W=dict(plastic=9062.2,liquid=19611,lsvessel=7498.9); OP=[('A','C'),('C','A'),('B','D'),('D','B')]; R=[]
dn=D.n-D.an-D.cn; dh=D.h-D.ah-D.ch; tagd=D.groupby('X')[['tag','ctag']].first(); tot=(tagd.tag-tagd.ctag).sum()
print('capsule events in opposite pairs per tag: ',O.loc['drawn'].loc[OP].n.sum()/O.loc['drawn'].groupby('X').tag.first().sum())
inner=lambda k:sum(W[c]*O.loc[c][k]/O.loc[c].N for c in W)
for nm,sel in(('opposite',OP),('adjacent',[p for p in D.index if p not in OP])):
    I=inner('n'); IH=inner('h'); IT=sum(W[c]*O.loc[c].groupby('X').tag.first().sum()/O.loc[c].N.iloc[0] for c in W)
    for s in [[p] for p in sel]+[sel]:
        n,h=dn.loc[s].sum(),dh.loc[s].sum(); e=np.sqrt(h/n*(1-h/n)/n)*np.sqrt(D.n.loc[s].sum()/n); ps=IH.loc[s].sum()/I.loc[s].sum(); rn=sum(O.loc[c].n.loc[s].sum() for c in W); es=np.sqrt(ps*(1-ps)/rn); cp=O.loc['drawn']; ca=[cp.n.loc[s].sum(),cp.h.loc[s].sum()]; ct=cp.groupby('X').tag.first().sum()
        # add the capsule: share .137 inner, .80 capsule of all triggers
        a_i,a_c=.11/IT,.82/ct; pall=(a_i*IH.loc[s].sum()+a_c*ca[1])/(a_i*I.loc[s].sum()+a_c*ca[0]); share=(n/tot-.82*ca[0]/ct)/(I.loc[s].sum()/IT)
        R.append(dict(what=nm,pair='+'.join(a+'>'+b for a,b in s) if len(s)<2 else 'all',n=D.n.loc[s].sum(),acc=D.an.loc[s].sum(),cos=D.cn.loc[s].sum(),P=h/n,e=e,G4_inner=ps,G4_all=pall,e_G4=es,ratio=h/n/pall,e_r=h/n/pall*np.hypot(e*n/h,es/ps),inner_share_from_rate=share))
R=pd.DataFrame(R); R.to_csv('opp.csv',index=False); print(R.round(3).to_string())
