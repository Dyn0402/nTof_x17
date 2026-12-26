import pandas as pd,numpy as np; pd.set_option('display.width',220)
s=lambda x:(np.quantile(x,.84)-np.quantile(x,.16))/2
D=pd.read_parquet('cache/arr.parquet'); D=D[(D.event_id%2==1)&~D.point_like&np.isfinite(D.t_arr_ns)]; O=[]
for a in 'ACD':
    d=D[D.arm==a]; i=d[d.kind=='own'].t_arr_ns; o=d[(d.kind=='other')&(d.nt==1)&(d.nw>=1)&(d.dca_source_mm.abs()<60)]
    # one clean off-time wall signal: every wall hit of the arm within 40 ns, and the plastic of the arm at the same time; no wall hit in time
    c=o[(o.tmax-o.tmin<40)&(o.tw.abs()>40)]; p=c[(c.tp-c.tw).abs()<20]; O.append(dict(arm=a,test='in time, own trigger',n=len(i),median=i.median(),width=s(i),e=s(i)/len(i)**.5*1.2,beyond150=(i.abs()>150).mean()))
    for lab,w in(('wall only',c),('wall + plastic',p)):
        for lo,hi in((-600,-300),(-300,-150),(-150,-40),(40,150),(150,300),(300,450),(450,600)):
            z=w[(w.tw>=lo)&(w.tw<hi)]; 
            if len(z)<15: continue
            r=z.t_arr_ns-z.tw; k=r.abs()<250; O.append(dict(arm=a,test=lab,lo=lo,hi=hi,n=len(z),median=r[k].median(),width=s(r[k]),e=s(r[k])/k.sum()**.5*1.25,within250=k.mean()))
        z=w[(w.tw.between(-250,450))]; r=z.t_arr_ns-z.tw; z=z[r.abs()<200]; f=np.polyfit(z.tw,z.t_arr_ns,1); b=[np.polyfit(*(lambda q:(q.tw,q.t_arr_ns))(z.sample(frac=1,replace=True,random_state=j)),1)[0] for j in range(100)]; O.append(dict(arm=a,test=lab+' slope (-250..450)',n=len(z),median=f[0],width=f[1],e=np.std(b)))
    # bias of in-time tracks with charge, angle, time since flash, position
    t=d[d.kind=='own']; t=t.assign(q=np.log(t.x_q_sum+t.y_q_sum),at=np.hypot(t.tanx,t.tany),ms=t.t_since_flash_ns/1e6)
    for n,b in(('charge quintile',pd.qcut(t.q,5,labels=False)),('|tan|',pd.cut(t['at'],[0,.05,.1,.2,.3,.4,.5,.71],labels=False)),('ms',pd.cut(t.ms,[12,16,20,26,35,50,76],labels=False)),('x 50 mm',t.x_local//50),('y 50 mm',t.y_local//50)): g=t.groupby(b).t_arr_ns.agg(['median',s,'size']); g=g[g['size']>150]; print(a,n,'median',g['median'].round(0).tolist(),'width',g.iloc[:,1].round(0).tolist())
    pull=t.t_arr_ns/t.t_arr_err_ns; print(a,'pull width',round(s(pull),3),'central 95 %/2',round((pull.quantile(.975)-pull.quantile(.025))/4,3))
O=pd.DataFrame(O); print(O.round(3).to_string()); O.to_csv('arrival.csv',index=False)
