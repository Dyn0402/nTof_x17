"""ratio.py -- own rebuild of data / 12B simulation.  Truth: geant's truth_normal (weights for the pipe axis at (10.9,7)).  Response of pairs: geant's new digitised events, one weight per event.
Response real/digitised: overlays of two tracks (tables of digi and csecond), both donors found again within 10 mm in both views and not point-like, in 4 bins of separation. -> ratio_base.csv, bench_own.csv, sim_pairs.parquet"""
from lib2 import *; import glob; from sim12 import tr,ok; W='w_10.9_7'; T=pd.read_parquet(W2+'holistic2/geant/dig/truth_normal.parquet'); T['key']=T.job.astype('int64')*10**8+T.event.astype('int64')*4+T.arm; BB=np.array([24,40,80,120,400.]); ST=np.r_[0,12,24,40,60,80,120,180,1e4]
def bench(f,a):
    d=pd.read_parquet(f); out=[]
    for r in d.itertuples():
        g=[(X['p0'],Y['p0'],min(f3(X['q_profile']),f3(Y['q_profile']))) for X,Y in tr(r.cand) if ok(X,Y)]; h=[any(abs(x-x0)<10 and abs(y-y0)<10 and f<.85 for x,y,f in g) for x0,y0 in ((r.x0_a,r.y0_a),(r.x0_b,r.y0_b))]; out.append((max(abs(r.x0_a-r.x0_b),abs(r.y0_a-r.y0_b)),h[0] and h[1] and len(g)==2,r.a,r.b))
    return pd.DataFrame(out,columns=['s','ok','a','b'])
D=W2+'holistic/digi/'; C=W2+'holistic2/csecond/'; O=pd.read_csv(S+'norm.csv'); rng=np.random.default_rng(1); RES=[];BE=[];SP=[]
for a in 'AC':
    t=T[T.arm==G4[a]]; w=t[W].to_numpy(); N=w.sum(); kd=t.kind.to_numpy(); fr={k:w[kd==k].sum()/N for k in ('pair','near','xray','lone')}
    e=pd.read_parquet(S+f'sim_ev_{a}.parquet'); L=pd.read_parquet(S+f'sim_trk_{a}.parquet'); L=L[L.real]; L['nr']=L.groupby('key').key.transform('size'); L=L.sort_values(['key','q'],ascending=[True,False]); q=L[L.nr==2]; i,j=q.iloc[::2].reset_index(drop=True),q.iloc[1::2].reset_index(drop=True); p=i[['key','kind']].copy()
    for v in ['x','y','tx','ty','q','f','t0x','t0y','nsx','nsy','chi','mx','my','resc','child']: p[v+'1']=i[v]; p[v+'2']=j[v]
    p=p[(p.f1<.85)&(p.f2<.85)]; one=L[L.nr==1]; p=geo(p,float(O[(O.arm==a)&(O.half=='all')].c0.iloc[0]),float(O[(O.arm==a)&(O.half=='all')].c1.iloc[0])); tt=t.set_index('key'); e=e.join(tt[['s','born','ke_1','ke_2','op2_','cosang','ox2','oy2','oz2',W]],on='key'); e['f1']=e.key.isin(L.key); e['two']=e.key.isin(p.key)
    e['wt']=0.; 
    m=e.kind=='pair'; b=np.digitize(e.s.fillna(0),ST)-1; tb=np.digitize(t.s.fillna(0),ST)-1
    for k in range(8): u=m&(b==k); e.loc[u,'wt']=e.loc[u,W]*(w[(kd=='pair')&(tb==k)].sum()/N/e.loc[u,W].sum())
    u=e.kind=='xray'; e.loc[u,'wt']=e.loc[u,W]*fr['xray']/e.loc[u,W].sum(); e=e[e.kind.isin(['pair','xray'])]
    o=pd.read_parquet(W2+f'holistic2/geant/dig/old_events_{a}.parquet'); o['kind']=o.kind.replace(dict(lone_p='lone',lone_r='lone')); rest=0; f1=(e.wt*e.f1).sum(); er=0
    for k in ('near','lone'): z=o[o.kind==k]; zw=z.wt/z.wt.sum(); f1+=fr[k]*(zw*z.found1).sum(); y=fr[k]*zw*z.keep; rest+=y.sum(); er+=(y**2).sum()
    # overlays
    R=[]; 
    for src,fs in (('real',[D+f'bench_{a}_real_s1.parquet',C+f'b2_{a}_run_116.parquet',C+f'b2_{a}_run_156.parquet']),('digi',[D+f'bench_{a}_digi_s1.parquet',C+f'b2_{a}_digi.parquet'])):
        x=pd.concat([bench(f,a).assign(fil=n) for n,f in enumerate(fs) if __import__('os').path.exists(f)]); x=x[x.s>=24]; x['b']=np.digitize(x.s,BB)-1; R.append(x)
    ef=[x.groupby('b').ok.mean() for x in R]; F=(ef[0]/ef[1]).to_numpy(); nd=[x.groupby('b').ok.size() for x in R]; Fe=F*np.sqrt(sum((1-z)/z/n for z,n in zip(ef,nd))).to_numpy()*1.4      # 1.4: donors are used several times
    for k in range(4): BE.append(dict(arm=a,lo=BB[k],hi=BB[k+1],real=ef[0][k],digi=ef[1][k],factor=F[k],err=Fe[k],n_real=nd[0][k],n_digi=nd[1][k]))
    p=p.join(e.set_index('key')[['wt','s','born','ke_1','ke_2','op2_','cosang','ox2','oy2','oz2']],on='key'); fac=np.where(p.sep<24,1.,F[np.clip(np.digitize(p.sep,BB)-1,0,3)]); p['w']=1e5*1.03/f1*p.wt*fac; p=p[p.w.notna()&(p.w>0)]; p['arm']=a; SP.append(p)
    P=p[p.kind=='pair'].w.sum(); X=p[p.kind=='xray'].w.sum(); r1=1e5*1.03*rest/f1*np.average(F,weights=[1,1,1,1]); ep=np.sqrt((p[p.kind=='pair'].w**2).sum()); ef_=np.sqrt(sum((p.w[np.digitize(p.sep,BB)-1==k].sum()*Fe[k]/F[k])**2 for k in range(4)))
    for h in ('all','even','odd'):
        n=O[(O.arm==a)&(O.half==h)].iloc[0]; off=O[(O.arm==a)&(O.half=='off')].iloc[0]; cs=.005*off.per1e5*1.0; keep={'A':.83,'C':.74}[a]; d=n.per1e5-keep*n.rand-cs; de=np.hypot(n.err,.1*keep*n.rand); m_=P+r1+.4*X; me=np.sqrt(ep**2+ef_**2+(1e5*1.03*er**.5/f1)**2+(.029*P)**2+(.3*X)**2+(.015*P)**2); RES.append(dict(arm=a,half=h,data=d,data_err=de,pair=P,xray=X,rest=r1,expected=m_,exp_err=me,ratio=d/m_,err=d/m_*np.hypot(de/d,me/m_),f1=f1,true_pair_pct=100*fr['pair']))
pd.DataFrame(BE).to_csv(S+'bench_own.csv',index=False); print(pd.DataFrame(BE).round(3).to_string()); R=pd.DataFrame(RES); R.to_csv(S+'ratio_base.csv',index=False); print(R.round(3).to_string()); pd.concat(SP).to_parquet(S+'sim_pairs.parquet')
