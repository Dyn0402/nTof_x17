"""kinksim.py -- the same kink in Geant4 (acscat's aimed 12B electrons born in wall and plastic of A or C, truth) + digitised angle residuals (joint, with tails) + Gaussian to the muon resolution; and the capsule-track tail with the same smearing.  -> tail.csv"""
import glob,numpy as np,pandas as pd; g=np.random.default_rng(8)
def digres(a):
    d=pd.read_parquet(f'/media/ucla/work/ntof_pass2/g4lib2/b12_digi/b12_{a}.parquet').drop(columns='cand'); d=d[(d.file=='lone')&(d.n_tracks>=1)&d.x_quality_ok.astype(bool)&d.y_quality_ok.astype(bool)&(d.x_tan_theta.abs()<.5)&(d.y_tan_theta.abs()<.5)]; r=d.x_tan_theta.astype(float)-d.tan_u; return r.to_numpy()
RD={a:digres(a) for a in 'AC'}; RD['D']=RD['A']; EX={'A':(.0049/.24)**2-.0122**2,'C':(.0062/.24)**2-.0091**2,'D':(.0055/.24)**2-.0122**2}
def smear(a,n): return g.choice(RD[a],n)+g.normal(size=n)*EX[a]**.5
def main():
    O=[]
    for pat,lab in (('wa','wall'),('pl','plastic')):
        F=sorted(glob.glob(f'../../holistic/acscat/sim/{pat}?.parquet')); q=pd.concat([pd.read_parquet(f).assign(file=f) for f in F]); q=q[(q.w_max-q.w_min)>=20]; q['trig']=(q.wall_bar_eV>.31e6)&(q.plas_bar_eV>2.8e6); q=q.sort_values('ke0',ascending=False).drop_duplicates(['file','event','arm']); j=q[q.arm==2].merge(q[q.arm==3],on=['file','event'],suffixes=('A','C')); j['ent']=np.where(j.vtx_zA>0,'A','C')
        tl=(j.gx0A-j.gx0C)/(j.gz0A-j.gz0C); sl=j.gx0A+tl*(-5.7-j.gz0A)+12.2
        for a,o in (('A','C'),('C','A')):
            k=(j.ent==o)&j['trig'+a]&(j['wall_bar_eV'+o]>.15e6)&(sl.abs()>40); z=j[k]; tx=z['px0'+a]/z['pz0'+a]; kk=(tx-tl[k]).to_numpy(); w=z.wtA.to_numpy(); m=(tx.abs()<.5).to_numpy()&(abs(z['py0'+a]/z['pz0'+a])<.5).to_numpy(); kk,w=kk[m],w[m]; ks=kk+smear(a,len(kk))
            W=lambda x,q:np.interp(q,np.cumsum(w[np.argsort(x)])/w.sum(),np.sort(x)); f=lambda x,c:(w*(abs(x)*240>c)).sum()/w.sum(); neff=w.sum()**2/(w**2).sum(); O.append(dict(what=f'crosser, born {lab}',arm=a,n=len(kk),s68=1e3*(W(ks,.84)-W(ks,.16))/2,f60true=f(kk,60),f40=f(ks,40),f60=f(ks,60),f100=f(ks,100),e60=(f(ks,60)/neff)**.5,ke=np.average(z['ke0'+a][m],weights=w)))
    Z=pd.read_parquet('cache/sim_b12_moved.parquet')
    for a in 'ACD':
        z=Z[Z.a=='ABCD'.index(a)]; r=smear(a,len(z)); tx=z['tx'].to_numpy()+r; m=(abs(tx)<.5)&(z.ty.abs()<.5).to_numpy(); s=(z.s.to_numpy()+240*r)[m]; O.append(dict(what='capsule 12B',arm=a,n=m.sum(),s68=1e3*(np.quantile(s,.84)-np.quantile(s,.16))/2/240,f60true=(z.s[m].abs()>60).mean(),f40=(abs(s)>40).mean(),f60=(abs(s)>60).mean(),f100=(abs(s)>100).mean(),e60=((abs(s)>60).mean()/m.sum())**.5,ke=z.ke0[m].mean()))
    O=pd.DataFrame(O); print(O.round(4).to_string()); O.to_csv('tail.csv',index=False)
    
if __name__=='__main__': main()
