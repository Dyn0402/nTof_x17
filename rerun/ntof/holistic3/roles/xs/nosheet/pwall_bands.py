"""pwall_bands.py -- test of P(wall) that is not in the fit: the share from the band 3-9 MeV must also describe P in other bands of the plastic energy. Second's classes without the sheet; even field. -> pwall_bands.csv"""
import sys; sys.argv=['x','old']; import io,contextlib
src=open('/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/pwall_fit.py').read()
BD=[(3,9),(3,3.6),(3.6,4.4),(4.4,5.5),(5.5,7),(7,9)]
src=src.split('OUT=[c for c')[0].replace("m=(E>=3)&(E<9); Q[c,l]=np.array([hw.sum(),m.sum(),(m&hit).sum()])/N","Q[c,l]=np.array([hw.sum()]+[z for lo,hi in BD for z in(((E>=lo)&(E<hi)).sum(),((E>=lo)&(E<hi)&hit).sum())])/N")
exec(src); CG=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/geant/field/production.csv').set_index('cls').carbon_g; OUT=[c for c in TG if c!='caps']; T=29.14
D=pd.read_parquet(W+'second/wall/wds.parquet',columns=['arm','t','E','Eo','hit','acc'],filters=[('t','>=',45)]); D=D[(D.E>=D.Eo)&(D.t<78)]; R=[]
for sh in(.15,.186,.21,.25):
    for arm in list('ABCD')+['all']:
        ls=list(L.values()) if arm=='all' else [arm]; C=sum(Q['caps',l] for l in ls); X=sum(CG[c]*Q[c,l] for c in OUT for l in ls); s=sh/(1-sh)*C[0]/X[0]; q=D if arm=='all' else D[D.arm=='ABCD'.index(arm)]
        for i,(lo,hi) in enumerate(BD): z=q[(q.E>=lo)&(q.E<hi)]; P=(z.hit-z.acc).mean(); R.append(dict(share=sh,arm=arm,band=f'{lo}-{hi}',data=P,e=(P*(1-P)/len(z))**.5,sim=(C[2+2*i]+s*X[2+2*i])/(C[1+2*i]+s*X[1+2*i]),spec=len(z),spec_sim=C[1+2*i]+s*X[1+2*i]))
R=pd.DataFrame(R); R['ratio']=R.data/R.sim; R['spec_ratio']=R.spec/R.spec_sim; R['spec_ratio']/=R.groupby(['share','arm']).spec_ratio.transform('first'); R.to_csv(O+'pwall_bands.csv',index=False)
print(R[R.arm=='all'].round(3).to_string()); print(R[(R.share==.21)].pivot(index='arm',columns='band',values='ratio').round(2).to_string())
