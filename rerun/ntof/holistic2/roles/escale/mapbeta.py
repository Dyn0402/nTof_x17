"""mapbeta.py -- do the cosmic muons follow the 12B-track light map? slope beta of ln(y cos) on ln R per bar with a truncated range around the peak, bootstrap error, null by shuffling; attenuation of beta by the statistical error of the map cells from the two half maps (1 - noise/variance). -> mapbeta.csv"""
from mapmu import *
rng=np.random.default_rng(5); GAP=dict(A=-16.35,B=-15.75,C=-17.3,D=-15.5); MP=pd.read_csv(H+'lmap_r_all.csv'); c=c[~c.psat.astype(bool)&(c.pa_on>0)]; c=c.assign(y=c.pa_on*c.cos,ul=c.u_p-c.arm.astype(str).map(GAP).astype(float)); D=[]
for (a,b),x in c.groupby([c.arm.astype(str),'bar']):
    if len(x)<80: continue
    n=f'{a}{int(b)}'; m=MP[MP.bar==n]; iu=((x.ul+250)//25).clip(0,19); iv=((x.v_p+150)//50).clip(0,5); lk=dict(zip(zip(((m.u+250)//25).astype(int),((m.v+150)//50).astype(int)),m.R)); R=np.array([lk.get((int(i),int(j)),np.nan) for i,j in zip(iu,iv)]); y=x.y.to_numpy(); md=np.median(y); k=np.isfinite(R)&(y>.55*md)&(y<1.8*md); D.append((n,np.log(R[k]),np.log(y[k])))
def slope(L): sx=[(r-r.mean(),y-y.mean()) for _,r,y in L]; return sum((r*y).sum() for r,y in sx)/sum((r*r).sum() for r,_ in sx)
def boot(L): return np.std([slope([(n,r[i],y[i]) for n,r,y in L for i in[rng.integers(0,len(r),len(r))]]) for _ in range(400)])
O=[dict(bar=n,n=len(r),beta=slope([(n,r,y)]),err=boot([(n,r,y)]),rms_lnR=r.std()) for n,r,y in D]; O.append(dict(bar='all',n=sum(len(r) for _,r,_ in D),beta=slope(D),err=boot(D)))
# expected beta if the map is light: the same truncation applied to muons scaled by the map
s=[]
for _ in range(200):
    L=[]
    for n,r,y in D: y0=rng.permutation(y)-0; z=y0+r-r.mean(); m=np.median(z); k=(z>m+np.log(.55))&(z<m+np.log(1.8)); L.append((n,r[k],z[k]))
    s.append(slope(L))
O=pd.DataFrame(O); O.to_csv(H+'mapbeta.csv',index=False); print(O.round(3).to_string()); print('expected beta for light %.2f +-%.2f'%(np.mean(s),np.std(s)))
g=pd.read_csv(H+'joint_r_even_map0.csv').set_index('bar').g_src; ce=pd.read_csv(H+'lmap_summary_r.csv').set_index('bar').centre; g1=pd.read_csv(H+'joint_r_even.csv').set_index('bar').g_src; print(pd.DataFrame(dict(g_nomap=g,centre=ce,g_map=g1)).T.round(3).to_string()); print('corr source offset vs centre dip',round(np.corrcoef(g,ce)[0,1],2),'means',g.mean().round(3),ce.mean().round(3),g1.mean().round(3),'rms',g.std().round(3),g1.std().round(3))
