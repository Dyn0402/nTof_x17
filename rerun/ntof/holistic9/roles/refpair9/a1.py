import numpy as np,pandas as pd
CAP=np.array([-12.2,-35.,-5.7]); AX=np.array([-.082,1.,.097]); AX/=np.linalg.norm(AX); rng=np.random.default_rng(9)
j=pd.concat([pd.read_parquet(f'pr_{i}.parquet') for i in range(4)],ignore_index=True); j['pair']=[''.join(sorted(a+b)) for a,b in zip(j.arm1,j.arm2)]; j['lab']=j.arm1+'>'+j.arm2; j=j[~(j.pair.str.contains('D')&(j.ms<26))].copy()
def vec(d,c,i): return d[[f'{c}_{x}{i}' for x in 'xyz']].to_numpy(float)
def lines(P1,D1,P2,D2):
    w=P1-P2;b=(D1*D2).sum(1);d=(D1*w).sum(1);e=(D2*w).sum(1);q=np.maximum(1-b*b,1e-9);s=(b*e-d)/q;t=(e-b*d)/q;A=P1+s[:,None]*D1;B=P2+t[:,None]*D2;V=(A+B)/2;v=V-CAP; return np.linalg.norm(A-B,axis=1),np.linalg.norm(v-(v@AX)[:,None]*AX,axis=1),V,s,t
def perp(P1,D1,M2): w=M2-P1; return np.linalg.norm(w-(w*D1).sum(1)[:,None]*D1,axis=1)
def mid(P,D,arm): n=np.where(np.isin(arm,('A','C')),2,0); r=np.arange(len(P)); return P-15*D/np.abs(D[r,n])[:,None]
def geo(P1,D1,P2,D2,a1,a2):
    do,vax,V,s,t=lines(P1,D1,P2,D2); m2=perp(P1,D1,mid(P2,D2,a2)); m1=perp(P2,D2,mid(P1,D1,a1)); return do,vax,V[:,1],np.minimum(m1,m2),m1,m2
if __name__=='__main__':
    # own time zeros: one per arm x wall group, medians iterated on pairs with lines <30 mm, vertex <60 mm
    ix=lambda a,g:np.array(['ABCD'.index(x) for x in a])*4+g.to_numpy(int)
    G=lambda d:geo(vec(d,'p0',1),vec(d,'d',1),vec(d,'p0',2),vec(d,'d',2),d.arm1.to_numpy(),d.arm2.to_numpy())
    j['doca'],j['vax'],j['Vy'],j['miss'],j['m1'],j['m2']=G(j); w=j[j.dt.notna()&(j.mv2>12)&j.g1.notna()].copy(); z0=dict(AB=22.,AD=10.,BC=-8.5,CD=-6.); zz=w.pair.map(z0); w['l0']=w.dt+np.where(w.arm1<w.arm2,zz,-zz); c=np.zeros(16); near=(w.doca<30)&(w.vax<60)&(w.l0.abs()<6)
    n=w[near]; i1,i2=ix(n.arm1,n.g1),ix(n.arm2,n.g2); y=n.l0.to_numpy()
    for _ in range(60):
        for q in range(16):
            v=np.r_[(y+c[i1])[i2==q],-(y-c[i2])[i1==q]]; 
            if len(v)>4: c[q]=.7*np.median(v)+.3*c[q]
    print('zeros',c.reshape(4,4).round(1).tolist(),'n',len(n)); w['dl']=w.l0-c[ix(w.arm2,w.g2)]+c[ix(w.arm1,w.g1)]
    e=np.sqrt(w.t_arr_err_ns2.astype(float).fillna(60)**2+400); w['tok']=(((w.t_arr_ns2-w.l0)/e).abs()<2.5)|(w.arm2=='B'); w=w[(w.l0.abs()<8)&w.tok].sort_values('mv2',ascending=False).drop_duplicates(['run','event_id','tag','arm1','track_id1','arm2','track_id2']); w.to_parquet('mine.parquet')
    s=w[(w.doca<20)&((w.Vy+35).abs()<45)]
    print('neighbour pairs after time, all',len(w))
    for a,b in ((0,20),(20,60),(60,150),(60,100),(100,150),(150,350)):
        q=s[(s.vax>=a)&(s.vax<b)]; l=q.dl[q.miss>=30]; print(a,b,'n',len(q),'line<30:',int((q.miss<30).sum()),'<15/20/40/60',[int((q.miss<x).sum()) for x in (15,20,40,60)],'| rest: dl mean %.2f +- %.2f, >1.5 ns %d; line pairs dl mean %.2f, >1.5: %d'%(l.mean(),l.std()/max(len(l),1)**.5,(l>1.5).sum(),q.dl[q.miss<30].mean(),(q.dl[q.miss<30]>1.5).sum()))
    f=s[s.vax.between(150,350)]; b=pd.read_parquet('../bigangle/in.parquet'); print('hist miss far',np.histogram(f.miss,[0,5,10,15,20,30,40,60,80,120,500])[0]); print(f.lab.value_counts().to_dict())
    # chance 1: mix events, same arm order; whole selection applied again
    M=[]
    for lab,g in w.groupby('lab'):
        for _ in range(max(1,int(4e5/len(g)))):
            p=rng.permutation(len(g)); h=g.iloc[p]; o=geo(vec(g,'p0',1),vec(g,'d',1),vec(h,'p0',2),vec(h,'d',2),g.arm1.to_numpy(),h.arm2.to_numpy()); M.append(pd.DataFrame(dict(doca=o[0],vax=o[1],Vy=o[2],miss=o[3],m1=o[4],m2=o[5],lab=lab,wt=1/int(max(1,4e5/len(g))))))
    M=pd.concat(M); k=M[(M.doca<20)&((M.Vy+35).abs()<45)]; print('MIXED, selection applied: ring, n per real sample, share with line <15,<30,<40')
    for a,b in ((0,20),(20,60),(60,150),(150,350)): q=k[(k.vax>=a)&(k.vax<b)]; print(a,b,round(q.wt.sum(),1),[round(np.average(q.miss<x,weights=q.wt),3) for x in (15,30,40)])
    # chance 2: shift track 2 in height and along its strips, pairs kept
    P1,D1,P2,D2=vec(f,'p0',1),vec(f,'d',1),vec(f,'p0',2),vec(f,'d',2); a1,a2=f.arm1.to_numpy(),f.arm2.to_numpy(); lat=np.where(np.isin(a2,('A','C'))[:,None],[1,0,0],[0,0,1])
    for dy,dx in ((0,0),(80,0),(-80,0),(120,0),(-120,0),(0,80),(0,-80),(0,120),(0,-120),(80,80),(-80,-80)): Q=P2+[0,dy,0]+dx*lat; print('shift y',dy,'side',dx,'line<30:',int((geo(P1,D1,Q,D2,a1,a2)[3]<30).sum()))
