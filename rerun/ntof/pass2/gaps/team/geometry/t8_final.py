"""D: raw strip speed vs the B-D line slope, all and in halves; raw/pass ratio; box durations on the same tracks; gap per half. Simulated closure."""
from t6_lines_raw import load; from t3_raw import *; import gap_lines as GL, warnings; warnings.filterwarnings('ignore')
rng=np.random.default_rng(2); cal=GL.Cal('D'); LO,HI=300,780
print('== data, D'); rat={'x':.968,'y':.960}
for p,g in (('x','z'),('y','y')):
    Q=load('D',p); Q=Q[(Q.ncl==1)&(Q.nsig>=5)&(Q.smax<3370)&(Q[f'j{g}'].abs()<.5)].reset_index(drop=True); S,M=np.stack(Q.S).astype(float),np.stack(Q.M).astype(float); j=Q[f'j{g}'].to_numpy(); u=Q.x_local_d.to_numpy(); d=(Q[f'd_{g}_d']/Q.d_x_d).to_numpy()
    for lab,c in (('all',u>-999),('x<0',u<0),('x>0',u>0)):
        T=cal.T(S[c]); Dh,_=dhat('D',T/rat[p]); s=speed(S[c],M[c],Dh,LO,HI); k=np.isfinite(s); s=s*np.sign(np.nansum(s*j[c])); v=line(j[c][k],s[k]); eT=np.std([cal.T(S[c][rng.integers(0,c.sum(),c.sum())]) for _ in range(20)])
        gap=v[0]*T/rat[p]/1e3; print(p,lab,'n',k.sum(),'v_raw %.2f +- %.2f'%v[:2],'T_box %.0f +- %.0f'%(T,eT),'gap %.1f +- %.1f'%(gap,gap*np.hypot(v[1]/v[0],eT/T)))
