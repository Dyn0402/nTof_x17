"""ratio.py -- method 3: tracks per own-arm trigger, dedicated / parasitic, same ms, same run (Mantel-Haenszel over runs).  Track: gated, not point-like, < 40 mm from the capsule axis (or any), arrival time in the IN window, at the fired wall group; random tracks from the late window subtracted.  Runs >= 84.
Also the random share itself. -> ratio.csv (par = all, even, odd)"""
from lib import *; import cr3; from cr2 import mask_tag
RR=cr3.ratio(); E=np.r_[1:26,30,40,50,76.].astype(float); n=len(E)-1; O=[]
if __name__=='__main__':
    for s in SUBS:
        if RUN[s]<84: continue
        t=pq.read_table(f'cache/t/{s}.parquet',columns=['ev','ms','ded','trig_A','trig_C','wg_A','wg_C']).to_pandas(); k=pq.read_table(f'cache/k/{s}.parquet',columns=['ev','arm','gated','dca_source_mm','t_arr_ns','point_like','p0_x','p0_z','d_x','d_z']).to_pandas(); k=k[k.gated&~k.point_like]; t['j']=np.digitize(t.ms,E)-1
        for a in 'AC':
            g=t[t['trig_'+a]&(t.j<n)]; q=k[k.arm==a]; u=(np.sign(q.p0_z)*332-q.p0_z)/q.d_z; q=q.assign(m=mask_tag(a,(q.p0_x+u*q.d_x).to_numpy())).merge(g[['ev','wg_'+a]],on='ev'); q['ok']=((2**np.maximum(q['wg_'+a],0).astype(int)).to_numpy()&q.m.to_numpy())>0
            i,l=(q.t_arr_ns>cr3.IN[a][0])&(q.t_arr_ns<cr3.IN[a][1]),(q.t_arr_ns>cr3.LT[0])&(q.t_arr_ns<cr3.LT[1]); near=q.dca_source_mm<40
            S=dict(raw=near,i=near&i&q.ok,l=near&l&q.ok,fi=~near&i&q.ok,fl=~near&l&q.ok,mi=near&i&~q.ok,ml=near&l&~q.ok); r=dict(n=1.)
            for c in (0,1):
                h=g[g.ded==bool(c)]; o=dict(run=RUN[s],odd=odd(s),arm=a,ded=c,j=np.arange(n),n=np.bincount(h.j,minlength=n)[:n])
                for nm,w in S.items(): o[nm]=np.bincount(h.j,h.ev.isin(q.ev[w]).astype(float),minlength=n)[:n]
                O.append(pd.DataFrame(o))
    O=pd.concat(O); O.to_csv('ratio_raw.csv',index=False); T=[]
    for par,X in (('all',O),('even',O[~O.odd]),('odd',O[O.odd])):
        for a in 'AC':
            rr=RR[a][0]; g=X[X.arm==a].groupby(['j','run','ded'])[['n','raw','i','l','fi','fl','mi','ml']].sum().reset_index()
            P,D=g[g.ded==0].set_index(['j','run']),g[g.ded==1].set_index(['j','run']); P,D=P.align(D,join='inner')
            for nm,sg in (('pt',lambda z:(z.i-rr*z.l,z.i+rr**2*z.l)),('all',lambda z:(z.i+z.fi-rr*(z.l+z.fl),z.i+z.fi+rr**2*(z.l+z.fl)))):
                kp,vp=sg(P);kd,vd=sg(D); N=P.n+D.n; w1=(kd*P.n/N).groupby('j').sum(); w0=(kp*D.n/N).groupby('j').sum(); r=w1/w0; e=r*np.sqrt((vd*(P.n/N)**2).groupby('j').sum()/w1**2+(vp*(D.n/N)**2).groupby('j').sum()/w0**2)
                fp=kp.groupby('j').sum()/P.n.groupby('j').sum(); fd=kd.groupby('j').sum()/D.n.groupby('j').sum(); rp=rr*P.l.groupby('j').sum()/P.i.groupby('j').sum(); rd=rr*D.l.groupby('j').sum()/D.i.groupby('j').sum()
                T.append(pd.DataFrame(dict(half=par,arm=a,sel=nm,lo=E[:-1],hi=E[1:],r=r.values,er=e.values,f_par=fp.values,f_ded=fd.values,rnd_par=rp.values,rnd_ded=rd.values)))
    T=pd.concat(T); T.to_csv('ratio.csv',index=False)
    x=T[(T.lo<22)]; print(x.assign(v=[f'{p:.3f}+-{q:.3f}' for p,q in zip(x.r,x.er)]).pivot(index='lo',columns=['arm','sel','half'],values='v')[[(a,s,h) for a in 'AC' for s in ('pt','all') for h in ('even','odd')]].to_string()); print(x[x.half=='all'].pivot(index='lo',columns=['arm','sel'],values=['f_par','f_ded','rnd_par','rnd_ded']).round(3).to_string())
