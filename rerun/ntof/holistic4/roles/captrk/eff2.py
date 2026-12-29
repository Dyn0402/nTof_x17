"""eff2.py -- efficiency for the second track from digitised events: 12B (geant's dig/out + dig/out12) and captures (dig/out), one code. y = kept second track (exactly two tracks matched to true electrons, both f < .85) x real/digitised factor by separation (second/bench_own.csv).
-> eff_sep.csv (y by separation, both samples), eff_test.csv (captures / 12B at equal separation), exp_second.csv (expected second tracks per found first track, %), fig_eff.png"""
import sys,glob,json,numpy as np,pandas as pd; W2='/media/ucla/work/ntof_pass2/'; G=W2+'holistic2/geant/dig/'; sys.path.insert(0,W2+'holistic3/second'); sys.argv=sys.argv[:1]
from sim12 import tr,ok,f3
ST=np.r_[0,12,24,40,60,80,120,180,1e4]; BB=np.array([24,40,80,120,400.]); BE=pd.read_csv(W2+'holistic3/second/bench_own.csv'); G4=dict(A=2,C=3); w='w_10.9_7'; rng=np.random.default_rng(12)
def events(out,steps,sel,arm,fac=True):
    k=steps.key.to_numpy(); assert (np.diff(k)>=0).all(); z0=steps[['trackID','u','v','w']].to_numpy(); s=sel.set_index('key'); F=BE[BE.arm==arm].factor.to_numpy(); R=[]
    for q in out.itertuples():
        r=s.loc[q.key]; i,j=np.searchsorted(k,[r.key0,r.key0+1]); z=z0[i:j]; ids=np.unique(z[:,0]); L=[]
        for X,Y in tr(q.cand):
            if not ok(X,Y): continue
            rx=abs(199.4-X['p0']+X['tan_theta']*(z[:,3]-35.1)-z[:,1]); ry=abs(Y['p0']-199.4-Y['tan_theta']*(z[:,3]-35.1)-z[:,2])
            if min(np.quantile(rx[z[:,0]==t],.3) for t in ids)<8 and min(np.quantile(ry[z[:,0]==t],.3) for t in ids)<8: L.append((X['p0'],Y['p0'],min(f3(X['q_profile']),f3(Y['q_profile']))))
        keep=len(L)==2 and max(L[0][2],L[1][2])<.85; sf=max(abs(L[0][0]-L[1][0]),abs(L[0][1]-L[1][1])) if keep else 0.; R.append((q.key,r.key0,r.kind,len(L)>=1,keep,sf,keep*(1. if sf<24 else F[min(max(np.digitize(sf,BB)-1,0),3)])))
    return pd.DataFrame(R,columns=['key','key0','kind','f1','keep','sf','y'])
def sample(a):
    s=pd.read_parquet(G+f'sel_{a}.parquet'); s['key0']=s.key; o=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(G+f'out/{a}_*.parquet'))+sorted(glob.glob(f'dig/out12/{a}_*.parquet'))]); x=pd.read_parquet(G+f'steps_{a}.parquet',columns=['key','trackID','u','v','w'],filters=[('key','in',list(set(o.key)))]); b=events(o,x,s,a).merge(s[['key','s','ke_1','ke_2',w]].rename(columns={w:'pt','ke_2':'ke2'}),on='key').merge(pd.read_parquet('dig/dudv12.parquet'),on='key',how='left'); b['src']='12B'
    s=pd.read_parquet(f'dig/sel_{a}.parquet'); o=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'dig/out/{a}_*.parquet'))]); x=pd.read_parquet(f'dig/steps_{a}.parquet',columns=['key','trackID','u','v','w']); c=events(o,x,s,a).merge(s[['key','s','du','dv','ke2','pt','src']],on='key'); return pd.concat([b,c],ignore_index=True)
def boot(v,k,n=400):      # mean and error with whole events (copies of one event stay together)
    g=pd.DataFrame(dict(k=k,v=v)).groupby('k').v.agg(['sum','size']).to_numpy(float)
    if len(g)==0: return np.nan,np.nan
    W=rng.poisson(1,(n,len(g))); return g[:,0].sum()/g[:,1].sum(),(W@g[:,0]/np.maximum(W@g[:,1],1)).std()
if __name__=='__main__':
    pd.set_option('display.width',220); E={a:sample(a) for a in 'AC'}; TB=[];TT=[];XP=[]; T=pd.read_parquet('dig/truth.parquet'); NS2=pd.read_csv(W2+'holistic3/second/nosheet_final.csv').query("build=='n12'").set_index('arm'); SF=pd.read_csv('simfinal.csv')
    pd.concat([E[a].assign(arm=a) for a in 'AC']).to_parquet('dig/events.parquet')
    for a in 'AC':
        e=E[a]; p=e[e.kind=='pair']; eff={}
        for sr in ('12B','capsule','frames'):
            q=p[p.src==sr]; eff[sr]=[]
            for k in range(8): z=q[(q.s>=ST[k])&(q.s<ST[k+1])]; m,er=boot(z.y,z.key0); eff[sr].append(m); TB.append(dict(arm=a,src=sr,lo=ST[k],hi=ST[k+1],n=len(z),events=z.key0.nunique(),eff=m,err=er))
        t12=np.array(eff['12B']); b=p[p.src=='12B']; bi=np.digitize(b.s,ST)-1; by=[b.y.to_numpy()[bi==k] for k in range(8)]
        for sr,q in [('capsule',p[p.src=='capsule']),('frames',p[p.src=='frames']),('both',p[p.src!='12B'])]:
            i=np.digitize(q.s,ST)-1; ex=t12[i]; g=pd.DataFrame(dict(k=q.key0,y=q.y,x=ex)).groupby('k')[['y','x']].sum().to_numpy(); W=rng.poisson(1,(400,len(g))); r=g[:,0].sum()/g[:,1].sum(); st=((W@g[:,0])/(W@g[:,1])).std(); n=np.bincount(i,minlength=8); tv=np.sqrt(sum((n[k]**2)*by[k].var()/len(by[k]) for k in range(8)))/ex.sum(); TT.append(dict(arm=a,src=sr,copies=len(q),events=q.key0.nunique(),cap_over_12B=r,err=np.hypot(st,r*tv)))
        cell=lambda q:(np.digitize(q.s,ST)-1)*3+np.digitize(np.minimum(q.du,q.dv),[8,24]); bc=cell(b); M=np.array([b.y[bc==k].mean() if (bc==k).sum()>=15 else np.nan for k in range(24)]); V=np.array([b.y[bc==k].var()/max((bc==k).sum(),1) for k in range(24)])      # both views: larger x smaller separation
        for sr,q in [('capsule',p[p.src=='capsule']),('frames',p[p.src=='frames']),('both',p[p.src!='12B'])]:
            i=cell(q); g_=np.isfinite(M[i]); q,i=q[g_],i[g_]; g=pd.DataFrame(dict(k=q.key0,y=q.y,x=M[i])).groupby('k')[['y','x']].sum().to_numpy(); W=rng.poisson(1,(400,len(g))); r=g[:,0].sum()/g[:,1].sum(); st=((W@g[:,0])/(W@g[:,1])).std(); n=np.bincount(i,minlength=24); TT.append(dict(arm=a,src=sr+' 2D',copies=len(q),events=q.key0.nunique(),cap_over_12B=r,err=np.hypot(st,r*np.sqrt(np.nansum(n**2*np.nan_to_num(V)))/M[i].sum())))
        # expected second tracks per found first track
        O=pd.read_parquet(G+f'old_events_{a}.parquet'); O['kind']=O.kind.replace(dict(lone_p='lone',lone_r='lone')); z=O[O.kind=='lone']; y0=(z.wt*z.keep).sum()/z.wt.sum(); f0=(z.wt*z.found1).sum()/z.wt.sum()
        for sr in ('capsule','frames'):
            t=T[(T.arm==G4[a])&(T.src==sr)]; tot=t.pt.sum(); c=e[e.src!='12B']
            for lab,ef in (('12B eff',t12),('own eff',np.array([boot(c.y[(c.kind=='pair')&(c.s>=ST[k])&(c.s<ST[k+1])],c.key0[(c.kind=='pair')&(c.s>=ST[k])&(c.s<ST[k+1])])[0] for k in range(8)]))):
                u=e[e.src=='12B'] if lab=='12B eff' else c; wt=u.pt if lab=='12B eff' else pd.Series(1.,index=u.index); mk=lambda k,v:np.average(u[v][u.kind==k],weights=wt[u.kind==k]); fr={k:t.pt[t.kind==k].sum()/tot for k in ('pair','near','xray','lone')}; q=t[t.kind=='pair']; P=(q.pt*ef[np.digitize(q.s,ST)-1]); f1=fr['pair']*mk('pair','f1')+fr['near']*mk('near','f1')+fr['xray']*mk('xray','f1')+fr['lone']*mk('lone','f1'); K=103./f1; pair=K*P.sum()/tot; near=K*fr['near']*mk('near','y'); xr=K*.4*fr['xray']*mk('xray','y'); lone=K*fr['lone']*y0
                en=np.sqrt(fr['near']**2*u.y[u.kind=='near'].var()/(u.kind=='near').sum())*K; sc=SF[(SF.arm==a)&(SF['sample']==sr)].set_index('scale').found; ed=abs(sc[1.05]-sc[.95])/2/sc[1.] if sr=='capsule' else .05
                st=K*np.sqrt((P**2).sum())/tot; XP.append(dict(arm=a,src=sr,eff=lab,true_pair=100*fr['pair'],near_true=100*fr['near'],f1=f1,pair=pair,near=near,xray=xr,false=lone,total=pair+near+xr+lone,stat=np.sqrt(st**2+(near**2/max((t.kind=='near').sum(),1))),e_class=np.sqrt(en**2+(.75*xr)**2+(.3*lone)**2),e_edge=ed*pair))
    TB,TT,XP=map(pd.DataFrame,(TB,TT,XP)); TB.to_csv('eff_sep.csv',index=False); TT.to_csv('eff_test.csv',index=False); XP.to_csv('exp_second.csv',index=False); print(TB.pivot_table(index=['arm','lo'],columns='src',values=['eff','err','events']).round(3).to_string()); print(TT.round(3).to_string()); print(XP.round(3).T.to_string())
