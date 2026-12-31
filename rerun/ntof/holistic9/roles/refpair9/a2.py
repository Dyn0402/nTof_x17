from a1 import *
w=pd.read_parquet('mine.parquet')
def full(P1,D1,P2,D2,a1,a2):
    do,vax,Vy,mi,m1,m2=geo(P1,D1,P2,D2,a1,a2); o=dict(doca=do,vax=vax,Vy=Vy,m1=m1,m2=m2); r=np.arange(len(P1))
    for t,(P,D,Q,E,b) in {'2':(P1,D1,P2,D2,a2),'1':(P2,D2,P1,D1,a1)}.items():
        M=mid(Q,E,b); n=np.where(np.isin(b,('A','C')),2,0); la=2-n; h=np.stack([D[r,la],D[r,n]],1); hh=np.linalg.norm(h,axis=1); dl=np.stack([(M-P)[r,la],(M-P)[r,n]],1)
        o['sl'+t]=np.abs(D[r,la]/D[r,n]); s=(dl*h).sum(1)/hh**2; o['hm'+t]=np.abs(dl[:,0]*h[:,1]-dl[:,1]*h[:,0])/hh; o['dy'+t]=P[:,1]+s*D[:,1]-M[:,1]
    return pd.DataFrame(o)
def add(d,h=None): h=d if h is None else h; return full(vec(d,'p0',1),vec(d,'d',1),vec(h,'p0',2),vec(h,'d',2),d.arm1.to_numpy(),h.arm2.to_numpy())
def cut(o,dm=40,sl=1.2): return ((o.m2<dm)&(o.sl2>sl))|((o.m1<dm)&(o.sl1>sl))
sel=lambda o:(o.doca<20)&((o.Vy+35).abs()<45)&(o.vax>=150)&(o.vax<350)
if __name__=='__main__':
    o=add(w); o.index=w.index; f=sel(o); print('data',f.sum(),'their cut',cut(o[f]).sum(),'30 mm',cut(o[f],30).sum())
    M=[]
    for lab,g in w.groupby('lab'):
        R=int(1e6/len(g))
        for _ in range(R): h=g.iloc[rng.permutation(len(g))]; x=add(g,h); x['wt']=1/R; x['lab']=lab; M.append(x[(x.doca<150)])
    M=pd.concat(M,ignore_index=True); q=M[sel(M)]; print('mixed: selected per sample %.1f, their cut %.3f, 30 mm %.3f'%(q.wt.sum(),np.average(cut(q),weights=q.wt),np.average(cut(q,30),weights=q.wt)))
    # labs weighted as the data
    k=o[f]; lb=w.lab[f]; print('with the data mix of combinations: %.3f'%sum((lb==l).mean()*np.average(cut(q[q.lab==l]),weights=q.wt[q.lab==l]) for l in lb.unique()))
    # height test without the 20 mm line cut
    B=np.arange(-200,201,20); 
    for sl in (0,1.2):
        for hm in (20,40):
            a=[]; m=[]
            for t in '12': s=(o['hm'+t]<hm)&(o['sl'+t]>sl); a.append(o['dy'+t][s]); u=(M['hm'+t]<hm)&(M['sl'+t]>sl); m.append((M['dy'+t][u],M.wt[u]))
            print('slope>',sl,'horizontal miss<',hm,'dy hist',np.histogram(np.concatenate(a),B)[0].tolist())
    for lab in sorted(w.lab.unique()):
        s=(w.lab==lab); print(lab,np.histogram(np.concatenate([o['dy'+t][s&(o['hm'+t]<40)&(o['sl'+t]>1.2)] for t in '12']),B)[0].tolist())
    s=((o.hm2<40)&(o.sl2>1.2)&(o.dy2.abs()<40))|((o.hm1<40)&(o.sl1>1.2)&(o.dy1.abs()<40)); print('peak pairs',s.sum(),'of them selected ring',(s&f).sum(),'slope 2 of peak (in gate?)', 'dl mean',w.dl[s].mean().round(2),'dl hist',np.histogram(w.dl[s],np.arange(-3.5,6.6,1))[0].tolist()); 
    print('which: line1 through 2:',((o.hm2<40)&(o.sl2>1.2)&(o.dy2.abs()<40)).sum(),'line2 through 1',((o.hm1<40)&(o.sl1>1.2)&(o.dy1.abs()<40)).sum())
    for i in '12':
        for c in ('q_rel','q_total','drift_len_mm','x_n_strips'): print(i,c,'peak',w.loc[s,c+i].astype(float).median().round(2),'others',w.loc[~s&(o.doca<20)&(o.vax<60),c+i].astype(float).median().round(2))
