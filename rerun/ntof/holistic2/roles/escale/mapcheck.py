"""mapcheck.py -- (1) maps of all bars from two independent halves of the even runs (116, 104, 100, 132, 114, 112, 102, 152, 130 against the others); (2) A and C against the old maps (wp/face_map.csv, made without the 12B simulation); light at the bar centre in each"""
import lmap as L; from lmap import *
OLD=pd.read_csv(H+'wp/face_map.csv'); print(OLD.columns.tolist(),len(OLD)); G1=[116,104,100,132,114,112,102,152,130]; O=[]
for a in ARM:
    t=T[T.arm==a]; u,v,_=cross(t,a); c=cells(u,v); r=t.run.to_numpy(); q=sm[sm[:,1]==inv_s[ARM.index(a)]]; rng=np.random.default_rng(3); Q=np.tile(q,(6,1)); ps=np.stack([S.smear_mV(Q[:,i],f'{a}{k+1}',rng) for k,i in enumerate((3,10))],1); ws=np.stack([S.smear_wall_mV(Q[:,i],f'{a}{k+1}',rng) for k,i in enumerate((17,20,23,26))],1); wo=(ws>[S.edge(f'W{a}{g}') for g in(1,2,3,4)]).any(1)
    for b in(0,1):
        n=f'{a}{b+1}'; e=[S.edge(f'{a}1'),S.edge(f'{a}2')]; cut=1.12*e[b]; i=(3,10)[b]; f=lambda k,s:Q[:,i+k]/np.maximum(Q[:,i],1e-3)+rng.normal(size=len(Q))*s; sc=cells(f(3,27),f(4,27)); amp=t[f'p{b+1}'].to_numpy(); kd=(amp>cut)&(amp/e[b]>t[f'p{2-b}'].to_numpy()/e[1-b])&(r%2==0); ko=wo&(ps[:,b]/e[b]>ps[:,1-b]/e[1-b]); M={}
        for h,ks in((0,np.isin(r,G1)),(1,~np.isin(r,G1))):
            f0=scale(np.median(amp[kd&ks]),ps[ko,b],cut)
            for ce in np.unique(c[kd&ks&(c>=0)]):
                x=amp[kd&ks&(c==ce)]; y=ps[ko&(sc==ce),b]
                if len(x)>=150 and (y>cut).sum()>250: M.setdefault(ce,{})[h]=(scale(np.median(x),y,cut)/f0,len(x))
        k=[c_ for c_ in M if len(M[c_])==2]; x=np.array([[M[c_][0][0],M[c_][1][0]] for c_ in k]); uu=np.array([UB[c_//10]+12.5 for c_ in k]); vv=np.array([VB[c_%10]+25 for c_ in k]); cen=(abs(uu-(-101.6 if b==0 else 101.6))<26)&(abs(vv)<51); o=dict(bar=n,cells=len(k),corr=np.corrcoef(x.T)[0,1],rms_diff=(x[:,0]-x[:,1]).std(),cen1=x[cen,0].mean(),cen2=x[cen,1].mean())
        z=OLD[(OLD.arm==a)&(OLD.bar==b+1)] if 'bar' in OLD else OLD[:0]
        if len(z):
            for lab,w in (('mix',z[z.u.isna()]),('cell',z[z.u.notna()])):
                if lab=='cell' and len(w): m=pd.read_csv(H+f'lmap_{SAMP}_all.csv'); m=m[m.bar==n]; j=[(p_.R,m.R[((m.u-p_.u)**2+(m.v-p_.v)**2).idxmin()]) for p_ in w.itertuples() if ((m.u-p_.u)**2+(m.v-p_.v)**2).min()<200]; j=np.array(j); o['corr_old']=np.corrcoef(j.T)[0,1] if len(j)>5 else np.nan; cc=(abs(w.u-(-101.6 if b==0 else 101.6))<26)&(abs(w.v)<51); o['cen_old']=w.R[cc].mean()
        O.append(o)
O=pd.DataFrame(O); O.to_csv(H+'mapcheck.csv',index=False); print(O.round(3).to_string())
