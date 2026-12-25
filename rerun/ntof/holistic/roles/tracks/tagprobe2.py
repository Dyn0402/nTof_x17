"""tagprobe2.py -- tagprobe.py with match's re-timed flags (wall group and plastic bar of the probe arm above 20 / 100 mV within 20 ns) and the fired group and bar required to be the ones the line points at.  All beam runs >= 84.
Group and bar numbering against position is learned from the tracks of the probe arm itself."""
import glob,re,csv,numpy as np,pandas as pd,sys
D='../match/flags3' if glob.glob('../match/flags3/*.parquet') and len(glob.glob('../match/flags3/*.parquet'))>=293 else '../match/flags2'; print(D)
reg={r['tag']:(int(r['run']),r['subrun']) for r in csv.DictReader(open('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv'))}
F={a:pd.read_parquet(f'cache/far_{a}.parquet',columns=['tag','ev','ms','cosmic','s','p0_x','p0_y','p0_z','d_x','d_y','d_z','run']) for a in 'AC'}; Z={'A':239.6,'C':-239.6}; Q=[]; own=[]
for a in 'AC':
    d=F[a]; d=d[~d.cosmic&(d.run>=84)&(d.ms>=4)].copy(); d['sub']=d.tag.map(lambda t:reg[t][1]); F[a]=d
for f in sorted(glob.glob(D+'/run_*.parquet')):
    m=re.match(r'run_(\d+)_(stat\w+)\.parquet',f.split('/')[-1]); r,s=int(m[1]),m[2]
    if r<84: continue
    g=pd.read_parquet(f,columns=['eventId','wmv_A','wg_A','pmv_A','pb_A','wmv_C','wg_C','pmv_C','pb_C']).rename(columns={'eventId':'ev'})
    for t,p in (('A','C'),('C','A')):
        d=F[t]; d=d[(d.run==r)&(d['sub']==s)&(d.s.abs()>40)]
        for nm,zz in (('m',239.6),('w',204.5+127.5),('p',204.5+218)):
            k=(np.sign(Z[p])*zz-d.p0_z)/d.d_z; d=d.assign(**{nm+'x':d.p0_x+k*d.d_x,nm+'y':d.p0_y+k*d.d_y})
        d=d[(d.mx.abs()<150)&(d.my.abs()<140)&(d.px.abs()<180)&(d.py.abs()<130)].merge(g,on='ev'); d=d[(d['wmv_'+p]>20)&(d['pmv_'+p]>100)].assign(probe=p,wg=lambda x:x['wg_'+p],pb=lambda x:x['pb_'+p]); Q.append(d[['tag','ev','ms','probe','mx','my','wx','px','wg','pb']])
        o=F[p]; o=o[(o.run==r)&(o['sub']==s)&(o.ms>30)&(o.s.abs()<20)].iloc[:400]; k=(np.sign(Z[p])*(332)-o.p0_z)/o.d_z; own.append(o.assign(wx=o.p0_x+k*o.d_x,probe=p).merge(g,on='ev')[['probe','wx','wg_'+p,'pb_'+p]].set_axis(['probe','wx','wg','pb'],axis=1))
Q=pd.concat(Q); own=pd.concat(own); c=own.groupby(['probe','wg']).wx.median().unstack(); b=own.groupby(['probe','pb']).wx.median().unstack(); print('group centres [mm]\n',c.round(0),'\nbar side\n',b.round(0))
Q['gx']=[c.loc[p,g] if g>=0 else np.nan for p,g in zip(Q.probe,Q.wg)]; Q['bx']=[b.loc[p,g] if g>=0 else np.nan for p,g in zip(Q.probe,Q.pb)]; Q['match']=((Q.wx-Q.gx).abs()<75)&(np.sign(Q.px)==np.sign(Q.bx))
rows=[]; e=[4,6,8,10,12,14,16,18,20,25,30,40,50,76]
for p in 'CA':
    d=Q[Q.probe==p]; q=F[p][['tag','ev','p0_x','p0_y']].merge(d[['tag','ev','mx','my']].drop_duplicates(['tag','ev']),on=['tag','ev']); h=q[np.hypot(q.p0_x-q.mx,q.p0_y-q.my)<70]; d=d.drop_duplicates(['tag','ev']); d['hit']=pd.MultiIndex.from_frame(d[['tag','ev']]).isin(pd.MultiIndex.from_frame(h[['tag','ev']]))
    for lo,hi in zip(e,e[1:]):
        g=d[(d.ms>=lo)&(d.ms<hi)]; m=g[g.match]; f=m.hit.mean(); u=g[~g.match].hit.mean(); rows.append(dict(probe=p,t0=lo,t1=hi,n=len(m),eff=f,err=(f*(1-f)/max(len(m),1))**.5,n_unmatched=len(g)-len(m),eff_unmatched=u))
R=pd.DataFrame(rows); R['rel']=R.eff/R.groupby('probe').eff.transform(lambda x:x.iloc[-3:].mean()); R.to_csv('tagprobe2.csv',index=False); print(R.round(3).to_string())
