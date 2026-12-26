"""wall2.py -- does the second track leave energy in the wall?  Pairs (f<0.85) whose tracks point to different 100 mm wall groups, both >= 10 mm from a group edge: pulse sum of the weaker track's group (|dt| < 40 ns after the arm offset).
Control: one-track events with a virtual second track drawn from the pairs (accidentals and scattering). Simulation: truth wall energy of the matched electron, digitised pairs. -> wall2.csv"""
from simsplit import *; import glob; F=json.load(open('/home/dylan/PycharmProjects/nTof_x17/mx_july_beam_qa/calib/adc_to_mv_run224524.json'))['factors']; C2='/media/ucla/work/ntof_pass1/context_r2/slim/'; SL='/media/dylan/data/x17/sept26_prelim/slim/'; OFF={'A':-16,'C':1}
B0=pd.read_parquet(H+'close/pairb_beam.parquet'); B0=B0[B0.fm<.85]; grp=lambda x,t:np.clip(np.floor((x+91.4*t+200)/100),0,3).astype(int); edge=lambda x,t:(lambda u:np.minimum(abs(u),np.minimum(abs(u-100),abs(u+100))))(x+91.4*t); fn=O+'cache_wall2.parquet'
if True:
    import os
    if not os.path.exists(fn):
        L=[]
        for a in 'AC':
            b=B0[B0.arm==a].copy(); b['kind']='pair'; e=pd.read_parquet(O+f'ev_{a}.parquet'); s=e[e.n==1].sample(60000,random_state=4); v=b.sample(60000,replace=True,random_state=5).reset_index(drop=True)
            q=pd.DataFrame(dict(run=s.run.astype(str).values,subrun=s.subrun.astype(str).values,tag=s.tag.astype(str).values,event_id=s.event_id.values,g1=grp(s.x_local.values,s.tanx.values),e1=edge(s.x_local.values,s.tanx.values),g2=grp(v.x_local2.values,v.tanx2.values),e2=edge(v.x_local2.values,v.tanx2.values),kind='single',arm=a,dt=0.,s=0.,q2=0.,near=0.))
            m=[abs(b[f'x_local{i}']-239.6*b[f'tanx{i}']-{'A':5.7,'C':27.5}[a]) for i in '12']
            L+=[pd.DataFrame(dict(run=b.run,subrun=b.subrun,tag=b.tag,event_id=b.event_id,g1=grp(b.x_local1.values,b.tanx1.values),e1=edge(b.x_local1.values,b.tanx1.values),g2=grp(b.x_local2.values,b.tanx2.values),e2=edge(b.x_local2.values,b.tanx2.values),kind='pair',arm=a,dt=b['dt'],s=b.s,q2=b.q_total2,near=np.minimum(*m))),q]
        L=pd.concat(L,ignore_index=True); R=[]
        for (r,s),g in L.groupby(['run','subrun']):
            f=f'ntof_hits_{r}_{s}.parquet'; f=C2+f if os.path.exists(C2+f) else SL+f
            h=pd.read_parquet(f,columns=['eventId','det','detn','dt_ns','amp'],filters=[('det','in',[0,2]),('is_control','==',0),('dt_ns','>',-60.),('dt_ns','<',60.)]); 
            for a,d in (('A',0),('C',2)):
                x=h[(h.det==d)&(abs(h.dt_ns-OFF[a])<40)]; w=g[g.arm==a]; x=x[x.eventId.isin(w.event_id)]; fm=F['WAL'+a]; mv=x.amp*x.detn.astype(int).astype(str).map(fm); z=mv.groupby([x.eventId,x.detn.astype(int)]).max().groupby([pd.Grouper(level=0),lambda i:0] if 0 else [mv.groupby([x.eventId,x.detn.astype(int)]).max().index.get_level_values(0),(mv.groupby([x.eventId,x.detn.astype(int)]).max().index.get_level_values(1)-1)//2]).sum(); z=z.unstack(fill_value=0).reindex(columns=range(4),fill_value=0).reindex(w.event_id.values,fill_value=0.).fillna(0).to_numpy(); w=w.copy(); w['a1']=z[np.arange(len(w)),w.g1]; w['a2']=z[np.arange(len(w)),w.g2]; R.append(w)
        pd.concat(R,ignore_index=True).to_parquet(fn)
W=pd.read_parquet(fn); out=[]
for a in 'AC':
    q=W[(W.arm==a)&(W.g1!=W.g2)&(W.e1>10)&(W.e2>10)]; p,c=q[q.kind=='pair'],q[q.kind=='single']; pr=p[abs(p['dt'])<150]; rn=p[abs(p['dt'])>250]
    for T in (4,8,15,25):
        f=lambda v,k='a2':(v[k]>T).mean(); er=lambda v:np.sqrt(f(v)*(1-f(v))/len(v)); print(f"{a} > {T} mV: stronger's group {f(pr,'a1'):.3f} | weaker's group, |dt|<150: {f(pr):.3f}±{er(pr):.3f} (n {len(pr)}), |dt|>250: {f(rn):.3f}±{er(rn):.3f} ({len(rn)}), one-track control {f(c):.3f}"); out.append(dict(arm=a,T=T,n=len(pr),prompt=f(pr),err=er(pr),offtime=f(rn),control=f(c)))
    for nm,b in (('near',[0,16,30,1e3]),('q2',[0,2200,3500,1e30]),('s',[0,60,120,400])): print('    >8 mV by',nm,[(f'<{h:.3g}',round((g.a2>8).mean(),3),len(g)) for l,h in zip(b[:-1],b[1:]) for g in [pr[(pr[nm]>=l)&(pr[nm]<h)]]])
    # simulation
    d=pd.read_parquet(H+'close/pairb_digi.parquet'); d=d[(d.arm==a)&(d.fm<.85)]; L=pd.read_parquet(D+f'sim_legs_{a}.parquet',columns=['key','trk','mx','x0','tx','q']); L=L[L.key.isin(d.key)]; s=pd.read_parquet(D+f'sel_{a}.parquet',columns=['key','file','event','arm']); s=s[s.key.isin(d.key)]
    T_=[]
    for fp in sorted(glob.glob('/media/ucla/work/ntof_pass2/g4lib2/parts_b12/*.parquet')):
        t=pd.read_parquet(fp,columns=['event','arm','track','wall_eV','file']); t['file']=t.file.astype(str); t=t.merge(s[['key','file','event','arm']],on=['file','event','arm']); T_.append(t) if len(t) else None
    if T_:
        T_=pd.concat(T_).set_index(['key','track']).wall_eV; T_=T_[~T_.index.duplicated()]; x=199.3-L.x0; L['g']=grp(x.values,L.tx.values); L['e']=edge(x.values,L.tx.values); L['w']=T_.reindex(pd.MultiIndex.from_arrays([L.key,L.mx.astype(int)])).fillna(0).to_numpy(); L=L.sort_values('q',ascending=False); a1=L.drop_duplicates('key').set_index('key'); a2=L[L.duplicated('key')].drop_duplicates('key').set_index('key'); j=a1.join(a2,lsuffix='1',rsuffix='2',how='inner').join(d.drop_duplicates('key').set_index('key').wt); j=j[(j.g1!=j.g2)&(j.e1>10)&(j.e2>10)]; print('   simulation: n',len(j),'stronger > 0.08 MeV %.3f; weaker > 0.05 / 0.08 / 0.15 / 0.25 MeV'%np.average(j.w1>8e4,weights=j.wt),[round(np.average(j.w2>t,weights=j.wt),3) for t in (5e4,8e4,1.5e5,2.5e5)],'±%.3f'%(.5/np.sqrt(len(j)))); b1,b2=pr.a1>8,pr.a2>8; w1,w2=j.w1>5e4,j.w2>5e4; g=lambda m:np.average(m,weights=j.wt); print('   both/only stronger/only weaker/none: data',[round(m.mean(),3) for m in (b1&b2,b1&~b2,~b1&b2,~b1&~b2)],'sim',[round(g(m),3) for m in (w1&w2,w1&~w2,~w1&w2,~w1&~w2)])
    else: print('sim files not found',s.file.iloc[0])
pd.DataFrame(out).to_csv(O+'wall2.csv',index=False)
