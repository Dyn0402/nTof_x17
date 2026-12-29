"""cosres.py -- angle errors of A and C from beam-off muons: the straight line between the two mesh points (479 mm apart) is the true direction; the tested chamber counts only when the OTHER chamber agrees with that line within 2.5 deg in both views. -> cosres.csv, cache/cosres.npz (residuals in radians, tan-like, x and y)"""
import numpy as np,pandas as pd
o=pd.read_parquet('cache/pairs_off.parquet'); o=o[o.pair=='AC'].copy(); print('A-C pairs beam off',len(o)); t=(o.t_arr_ns1.abs()<150)&(o.t_arr_ns2.abs()<150); print('both in time',t.sum(),'no time',o.t_arr_ns1.isna().mean())
P=lambda s:o[[f'p0_{q}{s}' for q in 'xyz']].to_numpy(float); D=lambda s:o[[f'd_{q}{s}' for q in 'xyz']].to_numpy(float); ch=P('1')-P('2'); R={}
for s in '12':
    d=D(s); d=d/d[:,2:3]; c=ch/ch[:,2:3]; R[s]=np.stack([d[:,0]-c[:,0],d[:,1]-c[:,1]],1); R['t'+s]=c[:,:2]
print("medians",np.median(np.abs(R["1"]),0),np.median(np.abs(R["2"]),0),np.isfinite(R["1"]).mean(),np.isfinite(R["2"]).mean(),np.median(R["t1"],0))
g=np.abs(R['t1']).max(1)<.45; lim=np.tan(np.radians(2.5)); O=[]
for a,s,u in (('A','1','2'),('C','2','1')):
    k=g&(np.abs(R[u]).max(1)<lim)&t.to_numpy(); r=R[s][k]; q=np.degrees(np.arctan(np.linalg.norm(r,axis=1)))
    for i,v in enumerate('xy'): m=np.median(r[:,i]); w=r[:,i]-m; O.append(dict(chamber=a,view=v,n=len(w),median_mrad=1e3*m,s68_mrad=1e3*np.percentile(abs(w),68),core_mrad=1e3*1.4826*np.median(abs(w)),beyond_5deg=(abs(w)>.0875).mean(),beyond_10deg=(abs(w)>.176).mean(),beyond_20deg=(abs(w)>.364).mean()))
    print(a,'space angle error beyond 10, 20, 30, 45 deg:',[round(float((q>x).mean()),5) for x in (10,20,30,45)],'n',len(q)); np.savez('cache/cosres_'+a+'.npz',r=r-np.median(r,0),t=R['t'+s][k])
O=pd.DataFrame(O); O.to_csv('cosres.csv',index=False); print(O.round(4).to_string())
