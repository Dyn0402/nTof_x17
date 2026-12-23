from bdlib import *
T=table(); print(len(T)); L=2*239.1
# check: which sign
for p,g in (('x','z'),('y','y')):
    T[f's_{p}']=np.sign(np.corrcoef(T[f'w_{p}'],T[f'j{g}'])[0,1])*T[f'w_{p}']
    print(p,'corr',np.corrcoef(T[f'w_{p}'],T[f'j{g}'])[0,1],'w vs v_t*d',np.median(T[f'w_{p}']/(T[f'd_{g}_d']/T.d_x_d)/T.v_t))
rows=[]
def fit(q,p,lab):
    g={'x':'z','y':'y'}[p]; o={'x':'y','y':'z'}[p]; vm=np.mean(1/q.v_t)
    y=(q[f's_{p}']/q.v_t).to_numpy()/ vm      # scale out v(t), result in um/ns at the harmonic mean v_t
    j=q[f'j{g}'].to_numpy(); one=np.ones(len(q)); Z=lambda c:q[c].to_numpy()
    out=dict(sel=lab,view=p,n=len(q))
    b,e,m,s=boot(np.c_[j,one],y); out.update(v=b[0],v_e=e[0],off=b[1]/b[0],sig=s/b[0])
    # free scale of D and of B positions, rotations: y = v/L (zD*a - zB*b + c*yD + d*yB + e)
    sg=1/( (q.p0_x_d-q.p0_x_b).median())
    X=np.c_[Z(f'p0_{g}_d')*sg,-Z(f'p0_{g}_b')*sg,Z(f'p0_{o}_d')*sg,Z(f'p0_{o}_b')*sg,one]
    b,e,m,s=boot(X,y); out.update(v_D=b[0],v_De=e[0],v_B=b[1],v_Be=e[1],rotD=b[2]/b[0],rotB=b[3]/b[0],rot_e=e[2]/b[0],sig2=s/b[0])
    # tilt: tan^2 term (chamber tilt a: tan' = (tan+a)/(1-a tan)) and cubic
    b,e,_,_=boot(np.c_[j,one,j**2,j**3],y); out.update(vtilt=b[0],vtilt_e=e[0],q2=b[2]/b[0],q3=b[3]/b[0],q3e=e[3]/b[0])
    rows.append(out)
for p in 'xy':
    g={'x':'z','y':'y'}[p]; o={'x':'y','y':'x'}[p]
    for lab,sel in (('good',good(T,p)&(T[f'j{g}'].abs()<.45)),('all',T[f'j{g}'].abs()<.45),('good, sep<20',good(T,p)&(T[f'j{g}'].abs()<.45)&(T.sep_mm<20)),
      ('good, runs<=106',good(T,p)&(T[f'j{g}'].abs()<.45)&(T.r<=106)),('good, 107-147',good(T,p)&(T[f'j{g}'].abs()<.45)&(T.r>106)&(T.r<148)),('good, >=149',good(T,p)&(T[f'j{g}'].abs()<.45)&(T.r>=149)),
      ('good, xD<0',good(T,p)&(T[f'j{g}'].abs()<.45)&(T.x_local_d<0)),('good, xD>0',good(T,p)&(T[f'j{g}'].abs()<.45)&(T.x_local_d>0)),
      ('good, xB<0',good(T,p)&(T[f'j{g}'].abs()<.45)&(T.x_local_b<0)),('good, xB>0',good(T,p)&(T[f'j{g}'].abs()<.45)&(T.x_local_b>0)),
      ('good, j>0',good(T,p)&(T[f'j{g}']<.45)&(T[f'j{g}']>.05)),('good, j<0',good(T,p)&(T[f'j{g}']>-.45)&(T[f'j{g}']<-.05))): fit(T[sel].reset_index(drop=True),p,lab)
R=pd.DataFrame(rows); pd.set_option('display.width',250); print(R.round(3).to_string(index=False)); R.to_csv(HERE/'t1_freealign.csv',index=False)
