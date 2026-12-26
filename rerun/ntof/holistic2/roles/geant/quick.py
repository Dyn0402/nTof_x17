"""quick.py [place] [resp: old|new] -- second tracks per 1e5 tracked events of A and C by found separation: data (csecond's table, random tracks x their overlay efficiency) against the 12B samples b12prod (normal wrap) and b12heavy (1.6 x) folded with the response by TRUE separation of digitised events x real/digitised (csecond accept.csv).
Models: normal, heavy, normal + free amount of one class of second electrons (by birth volume of the second electron).  -> quick_{place}_{resp}.csv, _models.csv"""
import sys,numpy as np,pandas as pd; S='/media/ucla/work/ntof_pass2/holistic2/geant/'; CS='/media/ucla/work/ntof_pass2/holistic2/csecond/'
PL=sys.argv[1] if len(sys.argv)>1 else '10.9_7'; RS=sys.argv[2] if len(sys.argv)>2 else 'old'
BT=np.array([0,12,24,40,60,80,120,180,400.]); BF=np.array([0,24,40,60,80,120,180,400.]); EFF={'A':.829,'C':.736}; EDG={'A':.012,'C':.017}; PB=1.03; G4={'A':2,'C':3}
AC=pd.read_csv(CS+'accept.csv'); PP=pd.read_csv(CS+'pairprop_sm.csv'); PP=PP[PP['var']=='sep']
def response(a):
    e=pd.read_parquet(S+f'dig/{"old" if RS=="old" else "all"}_events_{a}.parquet'); p=e[e.kind=='pair']; i=np.digitize(p.s_true,BT)-1; w=p.wt.to_numpy(); k=p.keep.to_numpy(); j=np.digitize(p.s_found.fillna(1),BF)-1; n=np.bincount(i,w,8); M=np.zeros((8,7)); np.add.at(M,(i[k],j[k]),w[k]); M/=n[:,None]; neff=n**2/np.bincount(i,w*w,8)
    N=e.wt.sum(); s=(e.wt*e.found1).sum()/N; q=e[(e.kind!='pair')&e.keep]; o=np.histogram(q.s_found,BF,weights=q.wt)[0]/N; o2=np.histogram(q.s_found,BF,weights=q.wt**2)[0]/N**2; return M,neff,s,o,o2
def factor(a): g=AC[AC.arm==a]; c=(BT[1:]+BT[:-1])/2; k=np.digitize(c,np.r_[g.sep_lo,g.sep_hi.iloc[-1]])-1; return g.factor.to_numpy()[k],g.factor_err.fillna(.2).to_numpy()[k],k
def predict(a,t,sel=None):
    """expected per 1e5 in found bins, covariance parts: truth statistics (diagonal), response matrix statistics"""
    w=t['w_'+PL].to_numpy(); N=w.sum(); p=(t.kind=='pair').to_numpy(); 
    if sel is not None: p=p&sel
    i=np.digitize(t.s[p],BT)-1; T=np.bincount(i,w[p],8)/N; T2=np.bincount(i,w[p]**2,8)/N**2; M,ne,s,o,o2=response(a); F,Fe,kk=factor(a); c=1e5*PB/s; y=c*((T*F)@M); V=np.diag((c*M*F[:,None]).T**2@T2) if 0 else (c*M*F[:,None]).T@np.diag(T2)@(c*M*F[:,None])
    for b in range(8):          # multinomial error of the row of the response matrix
        r=M[b]; V+=(c*T[b]*F[b])**2*(np.diag(r)-np.outer(r,r))/ne[b]
    for g in np.unique(kk): d=c*((T*np.where(kk==g,Fe,0))@M); V+=np.outer(d,d)       # overlay factor, one error per overlay bin
    if sel is None: R=(T*F*M.sum(1)).sum()/(T*M.sum(1)).sum(); y=y+c*o*R; V+=np.diag(o2)*(c*R)**2
    return y,V,s
def data(a):
    d=PP[PP.arm==a]; y=d.data.to_numpy()+(1-EFF[a])*d.random.to_numpy(); return y,np.diag(d.data_err.to_numpy()**2)+np.outer(.1*d.random,.1*d.random)
if __name__=='__main__':
    T={v:pd.read_parquet(S+f'dig/truth_{v}.parquet') for v in ('normal','heavy')}; Y=[];VD=[];out=[];res=[]
    for a in 'AC': y,v=data(a); Y.append(y); VD.append(v)
    blk=lambda A,B:np.block([[A,np.zeros_like(A)],[np.zeros_like(A),B]]); y=np.r_[Y[0],Y[1]]; VD=blk(*VD); X={}
    def full(P):
        m=np.r_[P[0][0],P[1][0]]; V=blk(P[0][1],P[1][1]); E=np.r_[np.full(7,EDG['A']),np.full(7,EDG['C'])]*m; V=V+blk(np.outer(E[:7],E[:7]),np.outer(E[7:],E[7:]))+np.outer(.029*m,.029*m); return m,V
    for v in T: X[v]=full([predict(a,T[v][T[v].arm==G4[a]]) for a in 'AC'])
    one=np.r_[np.ones(7),np.zeros(7)]; two=1-one
    for v,(m,V) in X.items():
        for lab,u in (('A',one),('C',two)):
            d,s=y@u,m@u; ed,em=np.sqrt(u@VD@u),np.sqrt(u@V@u); res.append(dict(model=v,arm=lab,data=d,data_err=ed,expected=s,exp_err=em,ratio=d/s,err=d/s*np.hypot(ed/d,em/s)))
        W=V+VD; r=res[-1]['ratio']/res[-2]['ratio']; g=np.r_[1/ (y@one)*np.ones(7),-1/(y@two)*np.ones(7)]; gm=np.r_[1/(m@one)*np.ones(7),-1/(m@two)*np.ones(7)]; er=r*np.sqrt(g@VD@g+gm@V@gm); res.append(dict(model=v,arm='C/A',ratio=r,err=er))
        for j in range(14): out.append(dict(model=v,arm='AC'[j//7],lo=BF[j%7],hi=BF[j%7+1],data=y[j],data_err=VD[j,j]**.5,expected=m[j],exp_err=V[j,j]**.5,ratio=y[j]/m[j],err=y[j]/m[j]*np.hypot(VD[j,j]**.5/y[j],V[j,j]**.5/m[j])))
    print(pd.DataFrame(res).round(3).to_string()); O=pd.DataFrame(out); print(O[O.model=='normal'].round(2).to_string()); O.to_csv(S+f'quick_{PL}_{RS}.csv',index=False); fits=[]
    def fit(name,cols,V,free):
        m0=cols[0]; W=np.linalg.inv(V+VD)
        if not free: r=y-m0; print(f'{name:58s} chi2 {r@W@r:5.1f}/14'); fits.append(dict(model=name,chi2=r@W@r,ndf=14)); return
        A=np.stack(cols[1:],1); C=np.linalg.inv(A.T@W@A); c=C@A.T@W@(y-m0); r=y-m0-A@c; print(f'{name:58s} chi2 {r@W@r:5.1f}/{14-len(c)}  factor',(c).round(2),'+-',np.sqrt(np.diag(C)).round(2)); fits.append(dict(model=name,chi2=r@W@r,ndf=14-len(c),par=c.round(3).tolist(),err=np.sqrt(np.diag(C)).round(3).tolist()))
    z=np.zeros(14); N,VN=X['normal']; H,VH=X['heavy']; fit('normal wrap, no free factor',[N],VN,0); fit('heavy wrap 1.6 x, no free factor',[H],VH,0); fit('normal x one common factor',[z,N],VN,1); fit('heavy x one common factor',[z,H],VH,1); fit('normal x one factor per chamber',[z,N*one,N*two],VN,1)
    for cl in ('wrap','capsule Al, gas','air','chamber'):
        P=[predict(a,T['normal'][T['normal'].arm==G4[a]],(T['normal'][T['normal'].arm==G4[a]].born==cl).to_numpy())[0] for a in 'AC']; c=np.r_[P[0],P[1]]; print('    class',cl,'per 1e5: A %.0f C %.0f'%(P[0].sum(),P[1].sum())); fit(f'normal + x times more second electrons born in: {cl}',[N,c],VN,1); fit(f'   same, A and C free',[N,c*one,c*two],VN,1)
    pd.DataFrame(fits).to_csv(S+f'quick_{PL}_{RS}_models.csv',index=False)
