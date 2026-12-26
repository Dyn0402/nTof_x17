"""simsplit.py -- data / (12B simulation x response) for the late second tracks (f<0.85) split by the event's own properties; quantile bins are quantiles of each sample's own tracked events for charge and scintillator heights. Randoms and cosmics subtracted flat per tracked event. -> simsplit.csv"""
from split import *; import json,sys
D=H+'digi/'; F=pd.read_csv(D+'final.csv').set_index('arm'); CR=pd.read_csv(H+'close/cut_ratio.csv'); CR=CR[CR['T']==.85].set_index('arm')
def miss(x,t): 
    x=x-np.median(x); b=[np.percentile(abs(x+s*t*239.6-np.median(x+s*t*239.6)),50) for s in (-1,1)]; s=(-1,1)[int(np.argmin(b))]; m=x+s*t*239.6; return m-np.median(m)
def sim(a):
    E=pd.read_parquet(D+f'sim_events_{a}.parquet'); E=E[E.nr>=1].copy(); N=pd.read_parquet(D+f'truth_{a}.parquet').kind.value_counts(); n=pd.read_parquet(D+f'sel_{a}.parquet',columns=['key','kind','P','Wl','up','uw']); w=N/n.kind.value_counts(); E['wt']=E.kind.map(w); E=E.merge(n.drop(columns='kind'),on='key')
    L=pd.read_parquet(D+f'sim_legs_{a}.parquet'); L=L[L.real].sort_values('q',ascending=False).drop_duplicates('key'); E=E.merge(L[['key','x0','y0','tx','ty','q','cx','cy']],on='key'); E['chi2dof_x']=[(lambda c:c['chi2']/c['dof'])(json.loads(c)) for c in E.cx]; E['chi2dof_y']=[(lambda c:c['chi2']/c['dof'])(json.loads(c)) for c in E.cy]
    p=pd.read_parquet(H+'close/pairb_digi.parquet',columns=['arm','key','fm','s']); p=p[p.arm==a].drop_duplicates('key'); E=E.merge(p[['key','fm','s']],on='key',how='left'); E['two']=(E.nr>=2)&(E.fm<.85); return E.rename(columns=dict(x0='x_local',y0='y_local',tx='tanx',ty='tany',q='q_total',P='pmv',Wl='wmv'))
def qnorm(d,a):   # charge per path / local gain (close's 25 mm cells and run medians); cells without a map entry use the chamber median
    gm=pd.read_parquet(H+'close/gain_map.parquet').g; gr=pd.read_parquet(H+'close/gain_run.parquet').g; r=d.run.astype(str); n=pd.MultiIndex.from_arrays([[a]*len(d),r]).map(gr).to_numpy(float)*np.nan_to_num(pd.MultiIndex.from_arrays([[a]*len(d),np.floor(d.x_local/25),np.floor(d.y_local/25)]).map(gm).to_numpy(float),nan=1.); return d.q_total/np.sqrt(1+d.tanx**2+d.tany**2)/n
def wq(x,w,qs): o=np.argsort(x.to_numpy()); c=np.cumsum(w.to_numpy()[o]); return np.interp(qs,c/c[-1],x.to_numpy()[o])
if __name__=='__main__':
    R=[]; QS=dict(q_total=6,qn=6,pmv=6,wmv=6); BN=dict(tm=[0,.1,.2,.3,.5],mx=[0,8,16,30,60,1e3],xc=[0,50,100,150,200],yc=[0,50,100,150,200])
    for a in 'AC':
        e,s=load(a),sim(a); 
        for d in (e,s):
            d['qn']=qnorm(d,a) if 'run' in d else d.q_total/np.sqrt(1+d.tanx**2+d.tany**2); d['tm']=np.maximum(abs(d.tanx),abs(d.tany)); d['mx']=abs(miss(d.x_local,d.tanx)); d['xc']=abs(d.x_local-(199.3 if d.x_local.median()>100 else 0)); d['yc']=abs(d.y_local-(199.3 if d.y_local.median()>100 else 0))
        sub=(CR.random[a]+CR.cosmic[a]); tot=100000*(s.wt*s.two).sum()/s.wt.sum(); resp=CR.expected[a]/tot; print(a,'subtracted',round(sub,1),'sim raw %.1f'%tot,'eff. response x 1.03 = %.3f'%resp,'overall ratio %.3f'%((e.two.mean()*1e5-sub)/CR.expected[a]))
        for v in [*QS,*BN]:
            if v in QS: qs=np.linspace(0,1,QS[v]+1); be=np.quantile(e[v],qs); bs=wq(s[v],s.wt,qs); be[-1]=bs[-1]=1e30; be[0]=bs[0]=-1e30
            else: be=bs=np.array(BN[v],float)
            i,j=np.digitize(e[v],be)-1,np.digitize(s[v],bs)-1; o=[]
            for k in range(len(be)-1):
                n,k2=(i==k).sum(),e.two[i==k].sum(); y=k2/n*1e5-sub; ey=k2**.5/n*1e5; z=s[j==k]; W=z.wt.sum(); t=z[z.two]; m=t.wt.sum()/W*1e5*resp; em=np.sqrt((t.wt**2).sum())/W*1e5*resp; o.append((y/m,y/m*np.hypot(ey/y,em/m))); R.append(dict(arm=a,var=v,bin=k,n=n,data=y,data_err=ey,exp=m,exp_err=em,nsim=len(t),ratio=o[-1][0],err=o[-1][1]))
            r=np.array(o); w=1/r[:,1]**2; m=(r[:,0]*w).sum()/w.sum(); print(f'{a} {v:8s} chi2 flat {((r[:,0]-m)**2*w).sum():5.1f}/{len(r)-1}  '+'  '.join('%.2f±%.2f'%x for x in o))
    pd.DataFrame(R).to_csv(O+'simsplit.csv',index=False)
