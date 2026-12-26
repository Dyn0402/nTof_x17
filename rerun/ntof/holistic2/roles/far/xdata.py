"""xdata.py -- crossing particles at TRIGGER level (no tracks): late two-wall events of opposite arms with |T| in the peaks, by which plastics fired and by direction; cosmics from the beam-off trees with the same cuts and live time.  Normalised to the 12B-like own-arm triggers of the two arms.  -> xdata.csv, cache/own_trg.csv"""
import numpy as np,pandas as pd,glob,os,json
WE=dict(A=28.5,B=36.7,C=40.,D=40.7); PE=dict(A=119.6,B=141.8,C=159.6,D=136.6); K=dict(A=(38.55,42.87),B=(75.,57.),C=(71.22,68.25),D=(45.64,58.01)); Z0={'AC':14.22,'BD':-12.42}
L=pd.read_csv('live.csv'); F=json.load(open('/home/dylan/PycharmProjects/nTof_x17/mx_july_beam_qa/calib/adc_to_mv_run224524.json'))['factors']
fw={a:np.array([F['WAL'+a][str(i)] for i in range(1,9)]).reshape(4,2).mean(1) for a in 'ABCD'}; fp={a:np.mean([F['PSS'+a]['1'],F['PSS'+a]['2']]) for a in 'ABCD'}
if not os.path.exists('cache/own_trg.csv'):   # own-arm triggers per arm and ms slice and run
    O=[]
    for f in sorted(glob.glob('../../holistic/match/flags3/run_*.parquet')):
        r=int(os.path.basename(f).split('_')[1])
        if r<84: continue
        d=pd.read_parquet(f,columns=['t_ns']+[f'{k}_{a}' for a in 'ABCD' for k in('wmv','tw','pmv','tp')]); d=d[d.t_ns>25e6]; b=np.digitize(d.t_ns/1e6,[25,40,74])
        for a in 'ABCD':
            m=(d[f'wmv_{a}']>WE[a])&(d[f'pmv_{a}']>PE[a])&((d[f'tp_{a}']-d[f'tw_{a}']).abs()<8)
            for i,n in((1,'25-40'),(2,'40-74')): O.append((r,a,n,int((m&(b==i)).sum())))
    pd.DataFrame(O,columns=['run','arm','ms','n']).groupby(['run','arm','ms']).n.sum().reset_index().to_csv('cache/own_trg.csv',index=False)
Ow=pd.read_csv('cache/own_trg.csv'); LT={'25-40':L[L.lo<40].live_s.sum(),'40-74':L[L.lo>=40].live_s.sum()}; COS=dict(A=5.89,B=5.90,C=5.97,D=5.70); TO=35355*.0785; R=[]
def cls(d,p,sign):
    a,b=p; A=(d.w0>WE[a])&(d.p0>PE[a]); B=(d.w1>WE[b])&(d.p1>PE[b]); lo0=d.p0>.65*np.mean(K[a]); lo1=d.p1>.65*np.mean(K[b]); t=d['T']; pk=((t.abs()-2.25).abs()<2)
    o={}
    # direction: T=t0-t1<0 -> 0 first -> arm0 is entry
    o['cross']=pk&(A|B); o['both']=pk&(A|B)&lo0&lo1; o['exit0_only']=pk&A&~lo1&(t>0); o['entry0_only']=pk&A&~lo1&(t<0); o['exit1_only']=pk&B&~lo0&(t<0); o['entry1_only']=pk&B&~lo0&(t>0); o['both_01']=o['both']&(t<0); o['both_10']=o['both']&(t>0); return o
for p in ('AC','BD'):
    a,b=p; d=pd.read_parquet(f'cache/fl_{p}.parquet').rename(columns=dict(wmv0='w0',wmv1='w1',pmv0='p0',pmv1='p1')); d['T']=d.dw-Z0[p]; d=d[(d.w0>22)&(d.w1>28)]
    o=pd.read_parquet(f'cache/off_{p}.parquet'); o=o.assign(w0=2*o.aa0*fw[a][o.g0],w1=2*o.aa1*fw[b][o.g1],p0=o.pa0*fp[a],p1=o.pa1*fp[b],T=o.z); o=o[(o.w0>22)&(o.w1>28)]
    for h in ('all','even','odd'):
        q=d if h=='all' else d[(d.run//2)%2==(h=='odd')]; ow=Ow if h=='all' else Ow[(Ow.run//2)%2==(h=='odd')]; fr=ow.n.sum()/Ow.n.sum()
        for ms in LT:
            l,u=map(float,ms.split('-')); s=q[(q.t_ns>l*1e6)&(q.t_ns<u*1e6)]; N=ow[ow.arm.isin([a,b])&(ow.ms==ms)].n.sum()-.93*(COS[a]+COS[b])*LT[ms]*fr; cs,co=cls(s,p,1),cls(o,p,1)
            for k in cs: n=cs[k].sum(); c=co[k].sum(); cc=c/TO*LT[ms]*fr*.93; ec=np.hypot(c**.5/TO*LT[ms]*fr,.08*cc); R.append(dict(pair=p,half=h,ms=ms,cls=k,n=n,cosmics=cc,net=n-cc,e=np.hypot(n**.5,ec),own=N,per1e5=1e5*(n-cc)/N,e5=1e5*np.hypot(n**.5,ec)/N))
R=pd.DataFrame(R); R.to_csv('xdata.csv',index=False); print(R[R.half=='all'].round(1).to_string())
for p in('AC','BD'):
    for h in('all','even','odd'): z=R[(R.pair==p)&(R.half==h)&(R.ms=='40-74')].set_index('cls'); print(p,h,'both share %.3f+-%.3f'%(z.net['both']/z.net['cross'],z.e['both']/z.net['cross']))
