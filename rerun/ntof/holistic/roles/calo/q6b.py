from lib import *
R=pd.read_csv('b12_response.csv').set_index(['arm','bar']); f=R.f.unstack().to_numpy(); q=R.c.unstack().to_numpy(); PM=2.
O=pd.read_parquet('q6_pairs.parquet'); N=np.load('q6_N.npy'); tb=[2,4,6,8,12,16,20,25,40,76]; opp=lambda a,b:(a+b).isin([2,4])&(a%2==b%2)
O['opp']=opp(O.arm,O.arm2)
# cosmics: beam-off, coincidence within 150 ns
c=add(data(OFF)); T=len(pulses(OFF))*.08; a=c.arm.to_numpy(); x=c[['P1','P2']].to_numpy(); x=(x/np.maximum(f[a]-q[a]*x,.2)).max(1); C_=pd.DataFrame(dict(e=c.run.astype('i8')*10**7+c.bunch,k=c.key,arm=c.arm,w=c.Wm,p=x,h=c.hw,liq=c.l)); X=C_[(C_.w>=.285)&(C_.p>=PM)]
m=C_[C_.h].merge(X,on='e',suffixes=('','2')); m=m[(m.arm!=m.arm2)&((m.k-m.k2).abs()<150)]; m['S']=m.w+m.p+m.w2+m.p2; m['opp']=opp(m.arm,m.arm2); print('cosmic two-arm Hz',(m.groupby('opp').size()/T).to_dict(),'hw Hz',C_.h.sum()/T)
hz={'hw':C_.h.sum()/T}
def simp(tags,w=None):
    d=pd.concat([sim(t)[0].assign(tg=t) for t in tags],ignore_index=True); a=d.arm.to_numpy(); p=d[['P1','P2']].max(axis=1); d['p']=p; d['w']=d[['E0','E1','E2','E3']].max(axis=1); d['e']=d.job.astype('i8')*10**8+d.event; 
    th=PT[a][:,None]/K[a]/ (f[a]/(1+q[a]*3.)) ; d['h']=(d.w>=WT[a]/W[a])&((d[['P1','P2']].to_numpy()>=th).any(1)); return d
def sp(d):
    Y=d[(d.w>=.285)&(d.p>=PM)]; m=d[d.h].merge(Y[['e','arm','w','p','tg']],on=['e','tg'],suffixes=('','2')); m=m[m.arm!=m.arm2]; m['S']=m.w+m.p+m.w2+m.p2; m['opp']=opp(m.arm,m.arm2); return m
b=simp([t for t in('b12m','b12d') if glob.glob(f'sim/{t}_*')]); l=simp(['lib']); cm=simp(['capm']); 
for nm,d in(('b12',b),('lib',l),('capm',cm)):
    m_=sp(d); wt=d.h.sum(); print(nm,'triggers',wt,'two-arm %% adj %.3f+-%.3f opp %.3f+-%.3f'%tuple(v for o in(False,True) for v in(100*(m_.opp==o).sum()/wt,100*(m_.opp==o).sum()**.5/wt)))
mb=sp(b); mc=pd.concat([sp(l),sp(cm)]); eS=np.array([4,5,6,7,8,9,10,11.5,13.4,16,20,30])
Nt=N.sum(1); tot=dict(zip(range(9),Nt)); rate=np.array([33e3,33e3,22e3,15e3,7e3,3.5e3,1.9e3,1.05e3,.47e3])*1. # approx emulated Hz, only for the cosmic share
rate[-1]=24/.0519; rate[-2]=24/.0519*np.exp((56.0-32)/29.14)
print('S edges',eS)
for o in(False,True):
    kc=np.histogram(m.S[m.opp==o],eS)[0]/T
    for i in range(9):
        z=O[(O.opp==o)&(O.t>=tb[i])&(O.t<tb[i+1])]; on=np.histogram(z.S[z.k=='on'],eS)[0]; of=np.histogram(z.S[z.k=='off'],eS)[0]; cs=kc*tot[i]/rate[i]; 
        print('opp' if o else 'adj',f'{tb[i]}-{tb[i+1]} ms','data',on,'acc',of,'cos',cs.round(0).astype(int),'net/trig %% %.3f+-%.3f'%(100*(on-of-cs).sum()/tot[i],100*(on+of).sum()**.5/tot[i]))
    print('  b12 sim shape',np.histogram(mb.S[mb.opp==o],eS)[0],' capture sim',np.histogram(mc.S[mc.opp==o],eS)[0])
