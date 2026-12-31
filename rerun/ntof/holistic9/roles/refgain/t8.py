from fit import *
m=pd.read_parquet('mu.parquet'); l=pd.read_parquet('late.parquet')
c=pd.read_parquet('ev.parquet',columns=['arm','cos','run','x_p0','y_p0','x_q_sum','y_q_sum','x_tan_theta','y_tan_theta','n_tracks','spark','stamp','event_id','fidx','emax','t_wall','t_since_flash_ns','x_n_flagged_strips','y_n_flagged_strips','x_n_strips'])
c=c[(c.spark==0)&(c.x_n_flagged_strips==0)&(c.y_n_flagged_strips==0)&(c.x_q_sum>0)&(c.y_q_sum>0)]; c['u']=np.where(c.cos,c.stamp+450,c.t_wall-7200); c=c[(c.u>1785.14e6)&(c.u<1786.35e6)]
s=np.sqrt(1+c.x_tan_theta**2+c.y_tan_theta**2); c['at']=np.sqrt(s**2-1); c=c[c['at']<.5]
for v in 'xy': c['l'+v]=np.log(c[f'{v}_q_sum']/s)
best={'A':(.5,10,.242),'C':(.4,6,.227),'D':(.7,5,.215)}
for a in 'ACD':
    z=c[c.arm==a].copy(); k,t,A=best[a]; z['q']=np.interp(z.u,gI,Q[KS.index(k),TS.index(t)]); z['cell']=(z.x_p0//20)*100000+(z.y_p0//20)*100+(z['at']//.1)
    for v in 'xy':
        z['g']=z['l'+v]+A*z.q; o=z.groupby(['cell','cos']).g.agg(['median','size']).unstack(); o=o[(o['size'].min(axis=1)>=15)]; d=o['median'][False]-o['median'][True]; w=1/(1/o['size'][False]+1/o['size'][True]); f=(d*w).sum()/w.sum()
        lo=z[(~z.cos)]; tt=lo.t_since_flash_ns/1e6; r=lo.g-lo.cell.map(lo.groupby('cell').g.median()); print(a,v,'electron/muon at the same place, angle, dose-corrected: %+.3f (%.0f %%)'%(f,100*(np.exp(f)-1)),'cells',len(o),'| time in ms after flash 26-35,35-50,50-70,70-100:',[round(r[(tt>=x)&(tt<y)].median(),3) for x,y in((26,35),(35,50),(50,70),(70,100))])
# restart: electrons only, no model
P1=P.unix_ts.values; g=np.diff(P1); l['h']=np.nan
for a in 'ACD':
    for j in np.where((g>4*3600)&(P1[:-1]>1.785e9))[0]:
        z=l[(l.arm==a)&(l.u>P1[j+1])&(l.u<P1[j+1]+8*3600)]; b=l[(l.arm==a)&(l.u>P1[j]-7200)&(l.u<P1[j])]; h=(z.u-P1[j+1])/3600; f=lambda q:(q.r+.0055*q.P).median(); print(a,pd.Timestamp(P1[j],unit='s').strftime('%d%b'),'before stop 0; after restart 0-.3,.3-.7,.7-1.5,1.5-3,3-5,5-8 h',[round(f(z[(h>=x)&(h<y)])-f(b),3) if ((h>=x)&(h<y)).sum()>100 else None for x,y in((0,.3),(.3,.7),(.7,1.5),(1.5,3),(3,5),(5,8))])
# bias sizes: q and gain in run 161 and runs 71-77 (beam history)
for nm,x,y in (('run161','2026-08-09 13:30','2026-08-09 18:00'),):
    u=np.arange(pd.Timestamp(x).timestamp(),pd.Timestamp(y).timestamp(),900); print(nm,{a:np.round(-best[a][2]*np.interp(u,gI,Q[KS.index(best[a][0]),TS.index(best[a][1])]),3).tolist() for a in 'ACD'})
