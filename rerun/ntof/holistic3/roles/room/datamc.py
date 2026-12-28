"""datamc.py -- data against Geant4 with the same cuts, per nominal pulse, 1.0-19 ms: plastic singles by energy, wall+plastic pairs by plastic energy, accidentals from side bands. -> spec_dm.csv, pairs_dm.csv
Data scale: early's Compton-step scale MV*SCL*gain. 12B and constant part removed with 32-63 ms, as early/tcomp.py. Pairs: |dt-dt0| < 12 ns, side bands at +-60 ns subtracted, wall >= hardware edge of the arm."""
import sys,os,pickle; HERE=os.getcwd(); sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/early']
from times import *; import ana
SCL=float(os.environ.get('SCL',1.2)); W2=float(os.environ.get('WSC',1.0)); ARM='ABCD'; WT=dict(A=29.,B=37.,C=40.,D=40.); PT=dict(A=120.,B=142.,C=160.,D=137.); WM={a:WT[a]/m/W2 for a,m in dict(A=85.,B=122.,C=120.,D=125.).items()}; F=dict(none=.154,B4C=.314,**{'3He prod':1.})
CF=['none','B4C','3He prod']; X={c:load(G[c]) for c in CF}; g=gains(X,X['3He prod'],list(MV),MV); ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14)
print('gains',{c:{k[3:]:round(g[c,k][1],2) for k in MV} for c in CF}); TE=X['none'][3]; ia,ib,il,im=np.searchsorted(TE,[.99,19.9,31.9,63.]); T0,T1=TE[ia],TE[ib]; fl=ex(T0,T1)/ex(TE[il],TE[im]); print('window',T0,T1)
EB=np.array([.5,.75,1,1.25,1.5,1.75,2,2.5,3,3.5,4,5,6,7,8.]); EP=np.array([1.5,2,2.5,3,4,5,6,7,8.]); sc=lambda c,k:MV[k]*SCL*g[c,k][1]
def sing(c,i,j,E,ks=MV): return sum(np.diff(cum(X[c][1][k][:,i:j].sum((0,1)),AE_/sc(c,k),E)) for k in ks)/X[c][2].sum()
AE_=X['none'][4]; late=sing('3He prod',il,im,EB)*fl; S=pd.DataFrame(dict(E0=EB[:-1],E1=EB[1:]))
for c in CF: S['d_'+c]=sing(c,ia,ib,EB)-F[c]*late
def pairs(c,a,lo,hi,sh,E=None):
    P=X[c][0]; q=P[P['arm']==ARM.index(a)]; m=np.where(q['bar']==1,sc(c,f'PSS{a}1'),sc(c,f'PSS{a}2')); e=q['p']/m; k=(q['w1']+q['w2']>=WT[a]); q,e=q[k],e[k]; L=q['dt'][(e>2)&(q['t']>2)]; h,b=np.histogram(L,np.arange(-100,101,2)); c0=b[h.argmax()]+1; c0=np.median(L[np.abs(L-c0)<8])
    s=(np.abs(q['dt']-c0-sh)<12)&(q['t']>=lo)&(q['t']<hi); q,e=q[s],e[s]; key=np.round(q['bunch']*1e6+q['t'],3); o=np.lexsort((-e,key)); hw=q['p']>=PT[a]; _,i=np.unique(key[o],return_index=True); _,ih=np.unique(key[hw],return_index=True); n=X[c][2].sum()
    return np.histogram(e[o][i],EP)[0]/n,len(ih)/n,np.histogram(e[o][i],EP)[0]
R=[]
for a in ARM:
    lt=[pairs('3He prod',a,TE[il],TE[im],s) for s in(0,60,-60)]; L=[lt[0][i]-(lt[1][i]+lt[2][i])/2 for i in(0,1)]
    for c in CF:
        p=[pairs(c,a,T0,T1,s) for s in(0,60,-60)]; ac=[(p[1][i]+p[2][i])/2 for i in(0,1)]; v=p[0][0]-ac[0]-F[c]*fl*L[0]; ks=[f'PSS{a}1',f'PSS{a}2']; s1=sing(c,ia,ib,EP,ks)-F[c]*fl*sing('3He prod',il,im,EP,ks)
        for i in range(len(EP)-1): R.append(dict(src='data',cfg=c,arm=a,E0=EP[i],pair=v[i],e=np.sqrt(p[0][2][i]+1)/X[c][2].sum(),acc=ac[0][i],single=s1[i],gmax=max(g[c,k][1] for k in ks)))
        R.append(dict(src='data',cfg=c,arm=a,E0=-1,pair=p[0][1]-ac[1]-F[c]*fl*L[1],acc=ac[1],e=np.sqrt(p[0][1]/X[c][2].sum()),single=0,gmax=max(g[c,k][1] for k in ks)))
MCS=dict(he=('eos/main','condor/main.sub','he_'),jn=('eos/july','condor/july.sub','jn_'),b4=('eos/main','condor/main.sub','b4_'),w20=('eos/wrap','condor/wrap.sub','w20_'),b4h=('eos/var2','condor/var2.sub','b4h_'),cov=('eos/var2','condor/var2.sub','cov_'),oh=('eos/main','condor/main.sub','oh_'))
os.chdir(HERE); AR='DBAC'
for s,(D_,sub,pre) in MCS.items():
    J={t:j for t,j in ana.jobs([sub]).items() if t.startswith(pre) and os.path.exists(f'{D_}/{t}_clu.root')}; n={}
    for j in J.values(): n[j['lo']]=n.get(j['lo'],0)+j['n']
    d=[]
    for t,j in J.items(): x=ana.clu(f'{D_}/{t}_clu.root')[['p0','p1','gm','arm','ms','kind','ntr']]; x['w']=ana.npulse(j['lo'],j['hi'])/n[j['lo']]; d.append(x)
    d=pd.concat(d); d=d[(d.ms>=T0)&(d.ms<T1)&(d.kind!=3)]; h=lambda x,w,E:np.histogram(x,E,weights=w)[0]; S['m_'+s]=h(d.p0,d.w,EB)+h(d.p1,d.w,EB); S['e_'+s]=np.sqrt(h(d.p0,d.w**2,EB)+h(d.p1,d.w**2,EB))
    for a in ARM:
        q=d[d.arm==AR.index(a)]; pm=q[['p0','p1']].max(axis=1); k=q.gm>WM[a]; pr=h(pm[k],q.w[k],EP); pe=np.sqrt(h(pm[k],q.w[k]**2,EP)+q.w.min()**2); s1=h(q.p0,q.w,EP)+h(q.p1,q.w,EP); hw=k&((q.p0>PT[a]/MV[f'PSS{a}1']/SCL)|(q.p1>PT[a]/MV[f'PSS{a}2']/SCL))
        for i in range(len(EP)-1): R.append(dict(src='mc',cfg=s,arm=a,E0=EP[i],pair=pr[i],e=pe[i],acc=0,single=s1[i],gmax=0))
        R.append(dict(src='mc',cfg=s,arm=a,E0=-1,pair=q.w[hw].sum(),e=(q.w[hw]**2).sum()**.5,acc=0,single=0,gmax=0))
R=pd.DataFrame(R); R.to_csv('pairs_dm.csv',index=False); S.to_csv('spec_dm.csv',index=False); pd.set_option('display.width',260)
S['r_he']=S['d_3He prod']/S.m_he; S['r_w20']=S['d_3He prod']/S.m_w20; S['r_none']=S.d_none/S.m_jn; S['r_b4']=S.d_B4C/S.m_b4; S['r_he-none']=(S['d_3He prod']-S.d_none)/(S.m_he-S.m_jn); S['r_w20-none']=(S['d_3He prod']-S.d_none)/(S.m_w20-S.m_jn); print(S.round(2).to_string())
print('hardware-edge triggers per pulse by arm (E0=-1), acc = accidentals in +-12 ns'); print(R[R.E0==-1].pivot_table(index=['src','cfg'],columns='arm',values=['pair','acc','gmax']).round(2).to_string())
for nm,arms in(('A+C',['A','C']),('all',list('ABCD'))):
    q=R[(R.E0>0)&R.arm.isin(arms)].groupby(['src','cfg','E0'])[['pair','single','acc']].sum(); q['P']=q.pair/q.single; print(nm); print(q.pair.unstack(0+2).round(1).to_string()); print('P(wall|plastic)'); print(q.P.unstack(2).round(3).to_string())
P,H,Q,TE,_=X['3He prod']
print('singles rates 3He prod, 5.7-8 ms [1/s per bar or wall channel]'); i,j=np.searchsorted(TE,[5.6,8.]); dt=(TE[j]-TE[i])*1e-3
for k in sorted(H): 
    h=H[k][:,i:j].sum((0,1))/Q.sum()/dt
    if k[:3]!='LIQ': print(k,f'{h.sum():.3g}',end='; ')
