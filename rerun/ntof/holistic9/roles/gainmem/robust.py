exec(open('t4.py').read().split("if __name__")[0]); O=json.load(open('fit.json')); R0={}
for a in 'ACD':
    o=O[a]; Aq,Bq=get('off',a),get('on',a); mid=1785.88e6
    def f(cc,Aq,Bq,k=o['k'],T=o['T']):
        q=pd.concat([Aq,Bq]); mk=lambda z: X(z,cc,[],a); XA,XB=mk(Aq),mk(Bq); M=np.zeros((len(q),1+XA.shape[1])); n=len(Aq); M[:n,0]=1; M[n:,1]=1; M[:,2:]=np.r_[XA[:,1:],XB[:,1:]]; c,x,_=fit(q,np.c_[M,-np.interp(q.u,U,S(k,T))],False); return round(float(c[-1]),3),round(x),len(q)
    z={'P only':['P'],'P,Tm2,He':C,'+outdoor T,H':C+['To','H'],'+drift velocity':C+['v@'],'+chamber current':C+['@_rs_imon'],'all':C+['To','H','v@','@_rs_imon']}
    r={n:f(cc,Aq,Bq) for n,cc in z.items()}; r['before 3 Aug']=f(C,Aq[Aq.u<mid],Bq[Bq.u<mid]); r['after 3 Aug']=f(C,Aq[Aq.u>mid],Bq[Bq.u>mid]); r['even bins']=f(C,Aq[Aq.b%2==0],Bq[Bq.b%2==0]); print(a,r); R0[a]=r
    im=E[a+'_rs_imon']; k=(E.u>1785.1e6)&(E.u<1786.34e6); on=k&(E.I>.7); of=k&(E.I<.01); print('   current beam on/off median',im[on].median().round(4),im[of].median().round(4),'after 2 Aug',im[on&(E.u>1785.7e6)].median().round(4),im[of&(E.u>1785.7e6)].median().round(4))
json.dump(R0,open('robust.json','w'))
