"""mapmu.py -- independent test of the light maps: cosmic muons of run_149 (beam off, no simulation, no threshold bias). Median pulse height / path length per region of the bar, over the bar median. Compared with the 12B-track map averaged over the same muon crossings. -> mapmu.csv"""
from ll import *; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ntof_calorimetry import mip_sample as MS,scint_ecal as SE
c=MS.load('cosmic'); c=c[SE.mip_selection(c)]; 
if __name__=='__main__':
    print(len(c),c.columns.tolist()); GAP=dict(A=-16.35,B=-15.75,C=-17.3,D=-15.5); ac=[k for k in('plas_mv','p_amp','amp_p','plas','amp') if k in c]; print(ac); print(c.head(2).T.to_string())
    GAP=dict(A=-16.35,B=-15.75,C=-17.3,D=-15.5); MP=pd.read_csv(H+'lmap_r_all.csv'); c=c[~c.psat.astype(bool)&(c.pa_on>0)&~c.pa_on.isna()]; c=c.assign(y=c.pa_on*c.cos,ul=c.u_p-c.arm.astype(str).map(GAP).astype(float)); O=[]
    for (a,b),x in c.groupby([c.arm.astype(str),'bar']):
        n=f'{a}{int(b)}'
        if len(x)<150 or n not in KMU and False: continue
        m=MP[MP.bar==n]; uc=-101.6 if b==1 else 101.6; sg=-1 if b==1 else 1; s=sg*(x.ul-uc); iu=((x.ul+250)//25).clip(0,19); iv=((x.v_p+150)//50).clip(0,5); lk=dict(zip(zip(((m.u+250)//25).astype(int),((m.v+150)//50).astype(int)),m.R)); R=np.array([lk.get((int(i),int(j)),np.nan) for i,j in zip(iu,iv)]); y=x.y.to_numpy(); v=x.v_p.abs().to_numpy(); s=s.to_numpy(); K=(abs(s)<85)&np.isfinite(R)
        md=np.median(y[K]); core=lambda q:np.median(q[(q>.6*md)&(q<1.7*md)])      # peak region
        cen=K&(abs(s)<26)&(v<51); rest=K&~cen; se=lambda q:1.25*q[(q>.6*md)&(q<1.7*md)].std()/np.sqrt(len(q)); r=core(y[cen])/core(y[rest]); er=r*np.hypot(se(y[cen])/md,se(y[rest])/md); lo,hi=[K&(R<=np.nanmedian(R[K])),K&(R>np.nanmedian(R[K]))]; r2=core(y[lo])/core(y[hi]); O.append(dict(bar=n,n=int(K.sum()),n_centre=int(cen.sum()),muon_centre_over_rest=r,err=er,map_centre_over_rest=R[cen].mean()/R[rest].mean(),muon_dark_over_bright=r2,err2=r2*np.hypot(se(y[lo]),se(y[hi]))/md,map_dark_over_bright=R[lo].mean()/R[hi].mean()))
    O=pd.DataFrame(O); O.to_csv(H+'mapmu.csv',index=False); print(O.round(3).to_string())
