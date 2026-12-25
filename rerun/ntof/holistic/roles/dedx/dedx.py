"""Q3: charge per path length on pass 2.  lnq = ln((x_q_sum+y_q_sum)/sec).  Correction steps: none, gain map in 8x8 mm cells (built on odd-hash events, applied to even), per sub-run median.
Samples: 12B (>= 25 ms, own arm trigger, single), cosmics (beam-off sub-runs, one single track in A and one in C of the same event).  Reference: Heed 3 GeV muons / 4-8 MeV electrons in 30 mm."""
import pandas as pd,numpy as np,glob
H='/media/dylan/data/x17/calorimetry/heed/'
def shape(l):
    l=l[np.isfinite(l)]; h,e=np.histogram(l,np.linspace(np.median(l)-1.5,np.median(l)+2.5,161)); from scipy.ndimage import gaussian_filter1d as g
    H_=g(h.astype(float),2); c=.5*(e[1:]+e[:-1]); q=np.exp(c); d=H_/q; i=d.argmax(); half=np.where(d>d[i]/2)[0]; mpv=q[i]; fw=(q[half[-1]]-q[half[0]])/mpv
    p=np.quantile(l,[.16,.5,.84]); return dict(n=len(l),mpv=mpv,fwhm=fw,s68ln=(p[2]-p[0])/2,lo=p[1]-p[0],hi=p[2]-p[1],f15=np.mean(l>p[1]+np.log(1.5)),f2=np.mean(l>p[1]+np.log(2)),f3=np.mean(l>p[1]+np.log(3)))
def heed(p,T,th='0'):
    z=np.load(f'{H}{p}_{T:g}_th{th}.npz'); return np.log(np.maximum(z['n_e'],1)*np.cos(np.radians(z['theta_trk'] if 'theta_trk' in z else float(th))))
def two(l,eff=(.1,),rng=np.random.default_rng(2)):
    q=np.exp(l); s=np.log(rng.choice(q,200000)+rng.choice(q,200000)); c=np.quantile(l,.9); c2=np.quantile(l,.95); return dict(eff10=np.mean(s>c),eff5=np.mean(s>c2))
if __name__=='__main__':
    out=[]
    for p,T in (('mu-',3000),('e-',2),('e-',4),('e-',8)): l=heed(p,T); out.append(dict(s=f'Heed {p}{T}',**shape(l),**two(l)))
    M=pd.read_parquet('trkscint.parquet',columns=['run','subrun','event_id','arm','x_q_sum','y_q_sum','tanx','tany','x_local','y_local','t_since_flash_ns','Epl'])
    M=M[M.t_since_flash_ns>25e6]; M['s']='12B'
    K=['run','subrun','tag','event_id','arm','x_q_sum','y_q_sum','tanx','tany','x_local','y_local','nt','cosmic']
    X=pd.read_parquet('trk.parquet',columns=K,filters=[('cosmic','==',True),('nt','==',1),('arm','in',['A','C'])]); X['na']=X.groupby(['tag','event_id']).arm.transform('nunique'); print('cosmic singles',len(X),'A&C',(X.na==2).sum()); X['s']=np.where(X.na==2,'cosmic AC','cosmic any')
    D=pd.concat([M,X]); D['sec']=np.sqrt(1+D.tanx**2+D.tany**2); D['l']=np.log((D.x_q_sum+D.y_q_sum)/D.sec); D=D[np.isfinite(D.l)&(D.x_local.abs()<190)&(D.y_local.abs()<190)]
    D['odd']=(D.event_id//7)%2; D['c']=((D.x_local+200)//8).astype(int)*100+((D.y_local+200)//8).astype(int); D['cx']=((D.x_local+200)//4).astype(int)
    for a in 'AC':
        for s in ('12B','cosmic AC'):
            d=D[(D.arm==a)&(D.s.str.startswith('cosmic') if s!='12B' else D.s==s)].copy(); d['sr']=d.run.astype(str)+d.subrun.astype(str)
            out.append(dict(s=f'{a} {s} raw',**shape(d[d.s==s].l),**two(d[d.s==s].l)))
            d['l1']=d.l-d.groupby('sr').l.transform('median')+d.l.median(); out.append(dict(s=f'{a} {s} +subrun',**shape(d[d.s==s].l1),**two(d[d.s==s].l1)))
            if s=='12B':
                o=d[d.odd==1]; g=o.groupby('c').l1.agg(['median','size']); gm=((g['median']-o.l1.median())*g['size']/(g['size']+15)); d['g']=d.c.map(gm).fillna(0.); d['l2']=d.l1-d.g; e=d[d.odd==0]; print(a,'gain map cell spread s68',np.round((np.quantile(gm[g['size']>50],.84)-np.quantile(gm[g['size']>50],.16))/2,3)); gm.to_csv(f'gainmap_{a}.csv'); GM=gm
                out.append(dict(s=f'{a} {s} +map',**shape(e.l2),**two(e.l2))); ce=e[(e.x_local.abs()<120)&(e.y_local.abs()<120)]; out.append(dict(s=f'{a} {s} +map centre',**shape(ce.l2),**two(ce.l2)))
                for lo,hi in ((2.9,3.7),(3.7,4.8),(4.8,7),(7,12)): x=e[e.Epl.between(lo,hi)]; print(a,'Epl',lo,hi,'median lnq',round(x.l2.median(),4))
                e[['run','subrun','event_id','l2','Epl','t_since_flash_ns','x_local','y_local','sec']].to_parquet(f'lnq_{a}.parquet')
            else:
                d['g']=d.c.map(GM).fillna(0.); d['l2']=d.l1-d.g; e=d[d.s==s]; out.append(dict(s=f'{a} {s} +12B map',**shape(e.l2),**two(e.l2)))
    O=pd.DataFrame(out); print(O.round(3).to_string()); O.to_csv('dedx_res.csv',index=False)
