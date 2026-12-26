"""pairprop.py -- second tracks per 1e5 tracked events (f<0.85) by properties of the PAIR, data - randoms - cosmics against the 12B simulation x response.  Randoms: a silent-arm track put on a real one-track event, so that 'stronger' and 'nearer' are formed as in the data. -> pairprop_sm.csv"""
from simsplit import *
C3=['x_local','y_local','tanx','tany','q_total']; B0=pd.read_parquet(H+'close/pairb_beam.parquet'); Cc=pd.read_parquet(H+'close/pairb_cosmic.parquet'); Dg=pd.read_parquet(H+'close/pairb_digi.parquet'); RL=pd.read_parquet(H+'close/randleg.parquet')
GM=pd.read_parquet(H+'close/gain_map.parquet').g; GR=pd.read_parquet(H+'close/gain_run.parquet').g
def gn(a,run,x,y):
    g=np.nan_to_num(pd.MultiIndex.from_arrays([[a]*len(x),np.floor(x/25),np.floor(y/25)]).map(GM).to_numpy(float),nan=1.); r=GR[a].median() if run is None else np.nan_to_num(pd.MultiIndex.from_arrays([[a]*len(x),run.astype(str)]).map(GR).to_numpy(float),nan=GR[a].median()); return g*r
h=lambda v:np.diff(np.percentile(v,[16,84]))[0]/2
def props(p,c,a='A',sim_=None):
    o=pd.DataFrame(index=p.index)
    for i in '12': n=sim_ if sim_ else gn(a,p.run if 'run' in p else None,p['x_local'+i],p['y_local'+i]); o['qn'+i]=p['q_total'+i]/np.sqrt(1+p['tanx'+i]**2+p['tany'+i]**2)/n; o['gain'+i]=n/(sim_ or GR[a].median())
    o['qmin']=o[['qn1','qn2']].min(axis=1)
    m=[p[f'x_local{i}']-p[f'tanx{i}']*239.6-c for i in (1,2)] ; m=np.abs(np.array(m)); o['near']=m.min(0); o['far']=m.max(0); o['weaker_miss']=m[1]; o['stronger_miss']=m[0]; o['sep']=np.maximum(abs(p.x_local1-p.x_local2),abs(p.y_local1-p.y_local2)); o['qratio']=p.q_total2/p.q_total1; o['q1']=p.q_total1; o['q2']=p.q_total2
    o['tmax1']=np.maximum(abs(p.tanx1),abs(p.tany1)); o['tmax2']=np.maximum(abs(p.tanx2),abs(p.tany2)); o['groups']=(np.floor((p.x_local1+p.tanx1*91.4+200)/100)!=np.floor((p.x_local2+p.tanx2*91.4+200)/100))*1.; return o
BN=dict(qmin=[0,.4,.55,.7,.85,1,1.3,2,1e30],gain2=[0,.7,.85,1.15,1.4,99],near=[0,8,16,30,60,1e3],far=[0,8,16,30,60,120,1e3],stronger_miss=[0,8,16,30,60,1e3],weaker_miss=[0,16,30,60,120,1e3],sep=[0,24,40,60,80,120,180,400],qratio=[0,.25,.4,.55,.7,.85,1.01],q1=[0,2500,3500,4500,6000,9000,1e30],q2=[0,1500,2200,3000,4000,6000,1e30],tmax1=[0,.1,.2,.3,.4,.51],tmax2=[0,.1,.2,.3,.4,.51])
if __name__=='__main__':
    R=[]; rng=np.random.default_rng(3)
    for a in 'AC':
        e=load(a); N=len(e); s1=e[e.n==1]; 
        sg=1. if abs(np.percentile(s1.x_local+239.6*s1.tanx,[16,84])).max()<abs(np.percentile(s1.x_local-239.6*s1.tanx,[16,84])).max() else -1.; assert sg==-1; c=np.median(s1.x_local-239.6*s1.tanx)
        b=B0[(B0.arm==a)&(B0.fm<.85)]; k=Cc[(Cc.arm==a)&(Cc.fm<.85)]; r=RL[(RL.arm==a)&(RL.f<.85)]; M=100000; u=s1.sample(M,random_state=1)[C3].reset_index(drop=True); v=r.sample(M,replace=True,random_state=2)[C3].reset_index(drop=True); d=np.maximum(abs(u.x_local-v.x_local),abs(u.y_local-v.y_local)); K=(d>15).to_numpy(); u,v=u[K].reset_index(drop=True),v[K].reset_index(drop=True); sw=(v.q_total>u.q_total).to_numpy()[:,None].repeat(5,1)
        w=pd.concat([u.where(~sw,v).add_suffix('1'),v.where(~sw,u).add_suffix('2')],axis=1); pr,pd_,pc=props(w,c,a),props(b,c,a),props(k,c,a); g=Dg[(Dg.arm==a)&(Dg.fm<.85)]; S=sim(a); g=g.copy()
        for i in '12': g['x_local'+i]=199.3-g['x_local'+i]     # simulated strip x runs against local x; tan keeps the sign of the data after this flip
        l=199.3-S.x_local; cs=np.median(l-239.6*S.tanx); 
        sn=(S.q_total/np.sqrt(1+S.tanx**2+S.tany**2)).median(); sg=np.sqrt(max(h(s1.x_local-239.6*s1.tanx)**2-h(l-239.6*S.tanx)**2,0)); G=pd.concat([g]*20,ignore_index=True); Gx=G.copy()
        for i in '12': Gx['tanx'+i]=G['tanx'+i]+rng.normal(0,sg/239.6,len(G))
        g=Gx; g['wt']=g.wt/20; print('  simulated legs smeared by %.1f mm at the source'%sg); ps=props(g,cs,a,sn); W=S.wt.sum(); resp=CR.expected[a]/(g.wt.sum()/W*1e5); print(a,'pairs',len(b),'sim',len(g),'resp',round(resp,3),'source x data %.1f sim %.1f'%(c,cs),'width 68: data %.1f sim %.1f'%(np.diff(np.percentile(s1.x_local-239.6*s1.tanx,[16,84]))[0]/2,np.diff(np.percentile(l-239.6*S.tanx,[16,84]))[0]/2))
        for v_,be in BN.items():
            h_=np.histogram(pd_[v_],be)[0]; hr=np.histogram(pr[v_],be)[0]/len(pr)*CR.random[a]; hc=np.histogram(pc[v_],be)[0]/len(pc)*CR.cosmic[a]; m=np.histogram(ps[v_],be,weights=g.wt)[0]*resp/W*1e5; m2=np.sqrt(20*np.histogram(ps[v_],be,weights=g.wt**2)[0])*resp/W*1e5; y=h_/N*1e5-hr-hc; ey=np.hypot(np.sqrt(h_)/N*1e5,.1*hr); q=y/np.maximum(m,1e-9); eq=q*np.hypot(ey/np.maximum(abs(y),.1),m2/np.maximum(m,1e-9)); o=np.isfinite(q)&(m>2); wt=1/eq[o]**2; mm=(q[o]*wt).sum()/wt.sum()
            print(f'{a} {v_:13s} chi2 {(((q[o]-mm))**2*wt).sum():6.1f}/{o.sum()-1} '+' '.join(f'<{hi:.4g}: {d_:.0f}/{e_:.0f}={x_:.2f}±{z_:.2f}' for hi,d_,e_,x_,z_ in zip(be[1:],y,m,q,eq))); R+=[dict(arm=a,var=v_,lo=l_,hi=h_,data=y_,data_err=ey_,random=hr_,expected=m_,expected_err=em_) for l_,h_,y_,ey_,hr_,m_,em_ in zip(be[:-1],be[1:],y,ey,hr,m,m2)]
    pd.DataFrame(R).to_csv(O+'pairprop_sm.csv',index=False)
