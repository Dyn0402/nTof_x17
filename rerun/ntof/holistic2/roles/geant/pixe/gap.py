"""gap.py <dir> -- X-rays in the gap of tracked, triggered arms for --pixe off, k and full (pixetest cluster): conversions per 1e5 tracked electrons, their energy spectrum, true second tracks -> gap.csv, gap_spec.csv
Tracked: e+- >= 20 mm in the gap, |tan| < 0.5, >= 4 MeV at its entry (close/xsel.py); triggered: wall bar >= 0.285 and plastic bar >= 3.2 MeV.  Conversion: photoelectron (with Auger electrons) of a photon in the drift gas, >= 1.5 keV, > 5 mm from the track at the same depth."""
import sys,glob,numpy as np,pandas as pd
I=sys.argv[1]; R=[]; SP={}; B=np.arange(1.5,14.01,.25)
for m in('off','k','full'):
    if not glob.glob(f'{I}/{m}_0*_arms.parquet'): continue
    n=0;X=[];np2=0;nd=0
    for f in sorted(glob.glob(f'{I}/{m}_0*_arms.parquet')):
        b=f[:-13]; nd+=int(open(b+'_skim.csv').read().split()[1].split(',')[0]); a=pd.read_parquet(f); a=a[(a.wall_max>=.285)&(a.plas_max>=3.2)][['event','arm']]
        t=pd.read_parquet(b+'_tracks.parquet'); t=t[t.full&(t.tu.abs()<.5)&(t.tv.abs()<.5)].merge(a,on=['event','arm']); np2+=(t.groupby(['event','arm']).size()>=2).sum(); t=t[t.ke>=4].sort_values('ke',ascending=False).drop_duplicates(['event','arm']); n+=len(t)
        x=pd.read_parquet(b+'_xray.parquet'); x=x[x.op=='phot'].merge(t[['event','arm','u','v','w','tu','tv']],on=['event','arm'],suffixes=('','_t')); x['r']=np.hypot(x.u-x.u_t-x.tu*(x.w-x.w_t),x.v-x.v_t-x.tv*(x.w-x.w_t)); X.append(x)
    x=pd.concat(X); x=x[(x.e_keV>=1.5)&(x.r>5)]; h=np.histogram(x.e_keV,B)[0]; SP[m]=h/n*1e5; SP[m+'_err']=h**.5/n*1e5; r=dict(pixe=m,decays=nd,tracked=n)
    for k,q in(('all',x),('Ar 2.7-3.3',x[x.e_keV.between(2.7,3.3)]),('steel 5.2-7.8',x[x.e_keV.between(5.2,7.8)]),('Cu 7.8-9.2',x[x.e_keV.between(7.8,9.2)])): r[k]=len(q)/n*1e5; r[k+' err']=len(q)**.5/n*1e5
    r['true pairs %']=100*np2/n; r['pairs err']=100*np2**.5/n; R.append(r)
r=pd.DataFrame(R); r.to_csv('gap.csv',index=False,float_format='%.4g'); print(r.round(3).T.to_string(header=False)); pd.DataFrame(dict(e_lo=B[:-1],**SP)).to_csv('gap_spec.csv',index=False,float_format='%.4g')
