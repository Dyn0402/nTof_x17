"""second.py [place] [--noxray] -- FINAL: second tracks per 1e5 tracked events of A and C (f < 0.85) by found separation, data against b12prod (normal wrap) and b12heavy (1.6 x).
expected(found bin) = 1.03 / s x [ sum over true-separation bins (true pairs per tracked, all 39.2e6 decays, weighted to the beam place) x (share of digitised pairs found, old + new events) x (real/digitised, csecond accept.csv) + (near, lone, X-ray events: share x found) x R ].
X-ray part: taken from the digitised events and scaled with XS = data / simulation of the point-like second tracks (f >= 0.85), see xpoints(). Errors: truth counts, response counts (multinomial), overlay factor per bin, edges, plastic-born 2.9 %, randoms 10 %, X-ray scale. -> second_{place}.csv, second_{place}_sum.csv, second_{place}_models.csv"""
import sys,numpy as np,pandas as pd; S='/media/ucla/work/ntof_pass2/holistic2/geant/'; CS='/media/ucla/work/ntof_pass2/holistic2/csecond/'
args=[a for a in sys.argv[1:] if a[0]!='-']; PL=args[0] if args else '10.9_7'; NOX='--noxray' in sys.argv; TAG='_noxray' if NOX else ''
BT=np.array([0,12,24,40,60,80,120,180,400.]); BF=np.array([0,24,40,60,80,120,180,400.]); EFF={'A':.829,'C':.736}; EDG={'A':.012,'C':.017}; PB=1.03; G4={'A':2,'C':3}; RR={'A':(.990,.032),'C':(.876,.030)}
AC=pd.read_csv(CS+'accept.csv'); PP=pd.read_csv(CS+'pairprop_sm.csv'); PP=PP[PP['var']=='sep']; CR=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/close/cut_ratio.csv').set_index(['arm','T'])
def ev(a):
    o=pd.read_parquet(S+f'dig/old_events_{a}.parquet'); n=pd.read_parquet(S+f'dig/new_events_{a}.parquet'); o['kind']=o.kind.replace(dict(lone_p='lone',lone_r='lone')); o['new']=False; n['new']=True; n['wt']=1.; return pd.concat([o,n],ignore_index=True)
def rates(a,E):
    """per kind: share with a found track, found second tracks by found bin (f < .85)"""
    out={}
    for k in ('pair','near','xray','lone'):
        q=E[E.kind==k]; w=q.wt.to_numpy(float) if k=='lone' else np.ones(len(q)); W=w.sum(); h=np.histogram(q.s_found[q.keep],BF,weights=w[q.keep.to_numpy(bool)])[0]/W; h2=np.histogram(q.s_found[q.keep],BF,weights=w[q.keep.to_numpy(bool)]**2)[0]/W**2; f1=(w*q.found1).sum()/W; out[k]=(f1,h,h2,len(q))
    # found1 of pairs: weights for the 1/3 subsample below 24 mm
    q=E[E.kind=='pair']; i=np.digitize(q.s_true,BT)-1; out['pair_f1']=np.array([q.found1[i==b].mean() for b in range(8)]); return out
def xpoints(a,E,t):
    """point-like second tracks (f >= .85): data excess over the electrons' own share, against the simulated X-ray events"""
    n=E[(E.kind=='xray')&E.new]; w=t['w_'+PL]; fx=w[t.kind=='xray'].sum()/w.sum(); hi=((n.fm>=.85)&n.keep_all).sum(); sim=1e5*fx*hi/len(n)/.895; d=CR.data[a,9.]-CR.data[a,.85]; de=1e5*np.sqrt((CR.pairs[a,9.]-CR.pairs[a,.85])*1e-5/CR.N[a,9.]); el=(CR.expected[a,9.]-CR.expected[a,.85]); return (d-el)/sim,np.sqrt(de**2+(.1*(CR.random[a,9.]-CR.random[a,.85]))**2+(.15*el)**2+((d-el)/max(hi,1)**.5)**2)/sim,d,el,sim,hi
def factor(a): g=AC[AC.arm==a]; k=np.digitize((BT[1:]+BT[:-1])/2,np.r_[g.sep_lo,g.sep_hi.iloc[-1]])-1; return g.factor.to_numpy()[k],g.factor_err.fillna(.2).to_numpy()[k],k
def predict(a,t,E,sel=None):
    w=t['w_'+PL].to_numpy(); N=w.sum(); kd=t.kind.to_numpy(); p=kd=='pair'; p=p&sel if sel is not None else p; i=np.digitize(t.s[p],BT)-1; T=np.bincount(i,w[p],8)/N; T2=np.bincount(i,w[p]**2,8)/N**2; r=rates(a,E); q=E[E.kind=='pair']; ii=np.digitize(q.s_true,BT)-1; M=np.zeros((8,7)); k=q.keep.to_numpy(bool); np.add.at(M,(ii[k],np.digitize(q.s_found[k],BF)-1),1.); n=np.bincount(ii,minlength=8); M/=n[:,None]
    fr={k_:w[kd==k_].sum()/N for k_ in ('near','xray','lone')}; ap=t[t.kind=='pair']; ip=np.digitize(ap.s,BT)-1; s=sum(fr[k_]*r[k_][0] for k_ in fr)+(np.bincount(ip,w[kd=='pair'],8)/N@r['pair_f1']); F,Fe,kk=factor(a); c=1e5*PB/s; A=c*M*F[:,None]; y=T@A; V=A.T@np.diag(T2)@A; Vd=np.zeros((7,7))
    for b in range(8): Vd+=(c*T[b]*F[b])**2*(np.diag(M[b])-np.outer(M[b],M[b]))/n[b]
    Vf=np.zeros((7,7))
    for g in np.unique(kk): d=c*((T*np.where(kk==g,Fe,0))@M); Vf+=np.outer(d,d)
    parts=dict(truth=V.sum()**.5,)
    if sel is None:
        R=RR[a][0]; yp=y.sum(); 
        for k_ in ('near','lone'): y=y+c*R*fr[k_]*r[k_][1]; Vd+=np.diag((c*R*fr[k_])**2*r[k_][2])
        if not NOX:
            xs,xe,*_=xpoints(a,E,t); xs=min(max(xs,0),1.5); z=c*fr['xray']*r['xray'][1]; y=y+xs*z; Vd+=np.diag((c*xs*fr['xray'])**2*r['xray'][2]); Vf+=np.outer(xe*z,xe*z); parts.update(xray=(xs*z).sum())
        parts.update(pairs=yp,rest=y.sum()-yp-parts.get('xray',0))
    parts.update(digi=Vd.sum()**.5,factor=Vf.sum()**.5,s=s); return y,V+Vd+Vf,parts
def data(a): d=PP[PP.arm==a]; return d.data.to_numpy()+(1-EFF[a])*d.random.to_numpy(),np.diag(d.data_err.to_numpy()**2)+np.outer(.1*d.random,.1*d.random)
blk=lambda A,B:np.block([[A,np.zeros_like(A)],[np.zeros_like(A),B]])
def full(P): m=np.r_[P[0][0],P[1][0]]; e=np.r_[np.full(7,EDG['A']),np.full(7,EDG['C'])]*m; return m,blk(P[0][1],P[1][1])+blk(np.outer(e[:7],e[:7]),np.outer(e[7:],e[7:]))+np.outer(.029*m,.029*m)
if __name__=='__main__':
    T={v:pd.read_parquet(S+f'dig/truth_{v}.parquet') for v in ('normal','heavy')}; E={a:ev(a) for a in 'AC'}; D=[data(a) for a in 'AC']; y=np.r_[D[0][0],D[1][0]]; VD=blk(D[0][1],D[1][1]); X={}; out=[]; res=[]; one=np.r_[np.ones(7),np.zeros(7)]; two=1-one
    for a in 'AC': t=T['normal'][T['normal'].arm==G4[a]]; print(a,'digitised',E[a].groupby(['kind','new']).size().to_dict()); print('   X-ray points f>=.85: data-electrons / simulation = %.2f +- %.2f  (data %.0f, electrons %.0f, simulation %.0f per 1e5; %d events)'%xpoints(a,E[a],t))
    for v in T:
        P=[predict(a,T[v][T[v].arm==G4[a]],E[a]) for a in 'AC']; X[v]=full(P)
        for a,p in zip('AC',P): print(v,a,{k:round(float(z),3) for k,z in p[2].items()})
    for v,(m,V) in X.items():
        for lab,u in (('A',one),('C',two)): d,s=y@u,m@u; ed,em=np.sqrt(u@VD@u),np.sqrt(u@V@u); res.append(dict(model=v,arm=lab,data=d,data_err=ed,expected=s,exp_err=em,ratio=d/s,err=d/s*np.hypot(ed/d,em/s)))
        r=res[-1]['ratio']/res[-2]['ratio']; g=one/(y@one)-two/(y@two); gm=one/(m@one)-two/(m@two); res.append(dict(model=v,arm='C/A',ratio=r,err=r*np.sqrt(g@VD@g+gm@V@gm)))
        for j in range(14): out.append(dict(model=v,arm='AC'[j//7],lo=BF[j%7],hi=BF[j%7+1],data=y[j],data_err=VD[j,j]**.5,expected=m[j],exp_err=V[j,j]**.5,ratio=y[j]/m[j],err=y[j]/m[j]*np.hypot(VD[j,j]**.5/y[j],V[j,j]**.5/m[j])))
    R=pd.DataFrame(res); print(R.round(3).to_string()); R.to_csv(S+f'second_{PL}{TAG}_sum.csv',index=False); pd.DataFrame(out).to_csv(S+f'second_{PL}{TAG}.csv',index=False); fits=[]; CLS={}
    # fits: covariance taken from the prediction scaled to the data's size, so that the common errors do not pull the fit down (d'Agostini)
    def fit(name,base,add,V,note=''):
        k=np.r_[np.full(7,(y@one)/(base@one)),np.full(7,(y@two)/(base@two))] if add else np.ones(14); W=np.linalg.inv(V*np.outer(k,k)+VD)
        if not add: r=y-base; c=e=np.array([])
        else: A=np.stack(add,1); C=np.linalg.inv(A.T@W@A); b=np.zeros(14) if note=='scale' else base; c=C@A.T@W@(y-b); r=y-b-A@c; e=np.sqrt(np.diag(C))
        fits.append(dict(model=name,chi2=r@W@r,ndf=14-len(c),par=c.round(2).tolist(),err=e.round(2).tolist())); print(f'{name:66s} chi2 {r@W@r:5.1f}/{14-len(c)}',c.round(2),'+-',e.round(2))
    N,VN=X['normal']; H,VH=X['heavy']; fit('normal wrap, nothing free',N,[],VN); fit('wrap 1.6 x, nothing free',H,[],VH); fit('normal x one common factor',N,[N],VN,'scale'); fit('wrap 1.6 x, x one common factor',H,[H],VH,'scale')
    for cl in ('wrap','capsule Al, gas','air','chamber'):
        P=[predict(a,T['normal'][T['normal'].arm==G4[a]],E[a],(T['normal'][T['normal'].arm==G4[a]].born==cl).to_numpy())[0] for a in 'AC']; c=np.r_[P[0],P[1]]; CLS[cl]=c; print('    second electron born in',cl,': A %.0f C %.0f per 1e5'%(P[0].sum(),P[1].sum())); fit(f'normal + x times more second electrons born in {cl}',N,[c],VN); fit('   the same, A and C separately',N,[c*one,c*two],VN)
    pd.DataFrame(dict(arm=['A']*7+['C']*7,lo=np.tile(BF[:-1],2),hi=np.tile(BF[1:],2),**CLS)).to_csv(S+f'second_{PL}{TAG}_classes.csv',index=False)
    pd.DataFrame(fits).to_csv(S+f'second_{PL}{TAG}_models.csv',index=False)
