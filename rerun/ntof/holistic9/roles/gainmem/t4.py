import re
src=open('t3.py').read(); a0=src.index("P=pd.read_parquet('pulses"); a1=src.index("@lru_cache"); a2=src.index("print('saturating")
exec(src[:a0].replace("from functools import lru_cache\nfrom math import exp\n","")); from functools import lru_cache; from math import exp
exec(src[a1:a2])
from scipy.optimize import minimize
import json
def S(k,T): return sat(round(float(k),4),round(float(T),3))
def prep(a,Aq,Bq):
    q=pd.concat([Aq,Bq]); XA,XB=X(Aq,C,[],a),X(Bq,C,[],a); M=np.zeros((len(q),5)); M[:len(Aq),0]=1;M[len(Aq):,1]=1; M[:,2:]=np.r_[XA[:,1:],XB[:,1:]]; return q,M
if __name__=='__main__':
    out={}
    KG=(.1,.15,.2,.25,.3,.4,.5,.6,.8,1,1.3,1.7); TG=(2,3,4,5,6,7,8,10,12,16)
    for a in 'ACD':
        Aq,Bq=get('off',a),get('on',a); q,M=prep(a,Aq,Bq); n=len(Aq); w=1/q.e.values; y=q.r.values; bl=(q.u//21600).astype(int).values; ub=np.unique(bl)
        SS={(k,T):np.interp(q.u,U,S(k,T)) for k in KG for T in TG}
        def best(ww): 
            b=None
            for kt,s in SS.items():
                MM=np.c_[M,-s]*ww[:,None]; c,*_=np.linalg.lstsq(MM,y*ww,rcond=None); x=((y*ww-MM@c)**2).sum()
                if b is None or x<b[0]: b=(x,*kt,c)
            return b
        b=best(w); rng=np.random.default_rng(5); bs=[]
        for _ in range(60):
            cnt=pd.Series(rng.choice(ub,len(ub))).value_counts(); z=best(w*np.sqrt(pd.Series(bl).map(cnt).fillna(0).values)); bs.append([z[1],z[2],z[3][-1],*z[3][2:5],z[3][-1]*z[1]*z[2]/(1+z[1]*z[2]),1/(z[1]+1/z[2])])
        bs=np.array(bs); lo,hi=np.quantile(bs,[.16,.84],axis=0).round(4); v=[b[1],b[2],b[3][-1],*b[3][2:5],b[3][-1]*b[1]*b[2]/(1+b[1]*b[2]),1/(b[1]+1/b[2])]
        print(a,'chi2 %.0f/%d'%(b[0],len(q)),'; '.join(f'{nm} {x:.3f} [{l:.3f},{h:.3f}]' for nm,x,l,h in zip(('k','T','amp','P','Tm','He','full-beam drop','charging time h'),v,lo,hi)))
        # off only -> predict on
        qa,Ma=Aq,M[:n]; bo=min(((fit(qa,np.c_[np.ones(n),Ma[:,2:],-SS[kt][:n]],False),kt) for kt in SS),key=lambda z:z[0][1]); (c,x,_),kt=bo
        yb=Bq.r.values+c[-1]*SS[kt][n:]; z=Bq.copy(); z['r']=yb; Mb=X(z,C,[],a); xp=fit(z,Mb,False)[1]; z['r']=Bq.r.values; x0=fit(z,Mb,False)[1]; xf=min(fit(z,np.c_[Mb,-SS[k2][n:]],False)[1] for k2 in SS); xs=fit(z,np.c_[Mb,-SS[kt][n:]],False)
        print('   muons only: k,T',kt,'amp %.3f chi2 %.0f/%d'%(c[-1],x,n),'| electrons: no dose %.0f, predicted by muons %.0f (free scale %.2f -> %.0f), own best fit %.0f /%d'%(x0,xp,xs[0][-1]/c[-1],xs[1],xf,len(Bq)))
        out[a]=dict(k=b[1],T=b[2],c=b[3].tolist(),chi2=b[0],n=len(q),lo=lo.tolist(),hi=hi.tolist(),v=v,mu_only=[*kt,float(c[-1])],x0=x0,xp=xp,xf=xf,nb=len(Bq),cov=float(xs[0][-1]/c[-1]))
    json.dump(out,open('fit.json','w'))
    r=pd.read_parquet('r.parquet',columns=['arm','smp','u','r','l','x_local','y_local','run'])
    r['R']=np.hypot(r.x_local,r.y_local+20); r['loc']=0.
    for a in 'ACD':
        d=r[r.arm==a].copy(); o=out[a]; on=d.smp=='on'; key=((d.x_local+200)//20).astype(int)*100+((d.y_local+200)//20).astype(int); gm=(d.l-d.r)[on].groupby(key[on]).median(); d['gm']=key.map(gm); hi,lo=d.gm[on].quantile([.67,.33])
        for nm,m in (('R<50',d.R<50),('50-90',d.R.between(50,90)),('90-130',d.R.between(90,130)),('>130',d.R>130),('gain low',d.gm<lo),('gain mid',d.gm.between(lo,hi)),('gain high',d.gm>hi)):
            L=[]
            for sm in('off','on'):
                z=d[m&(d.smp==sm)]; W=1200; g=z.groupby((z.u//W).astype(int)); q=pd.DataFrame(dict(r=g.r.median(),n=g.size(),u=g.u.mean())); q=q[q.n>25]; q['e']=1.35*{'off':.55,'on':.43}[sm]/np.sqrt(q.n); L.append(q)
            q,M=prep(a,*L); w=1/q.e.values
            # amplitude and T fixed: k free; and full-beam drop with free amplitude at the global k,T
            c,x,_=fit(q,np.c_[M,-np.interp(q.u,U,S(o['k'],o['T']))],False); cv=np.linalg.inv((np.c_[M,-np.interp(q.u,U,S(o['k'],o['T']))]*w[:,None]).T@(np.c_[M,-np.interp(q.u,U,S(o['k'],o['T']))]*w[:,None])); 
            xs=[(fit(q,np.c_[M,-np.interp(q.u,U,S(k,o['T']))],False)[1:2][0],k) for k in KG]; mn=min(xs); f=max(1,mn[0]/len(q)); okk=[k for z,k in xs if z<mn[0]+f*2]
            print('  ',a,f'{nm:9s} n {int(q.n.sum())} amp ratio {c[-1]/o["c"][-1]:.2f}+-{1.5*cv[-1,-1]**.5/o["c"][-1]:.2f}  k best {mn[1]} ({okk[0]}-{okk[-1]}) chi2 {x:.0f}/{len(q)}')
