import pandas as pd,numpy as np
r=pd.read_parquet('rest.parquet'); R=pd.read_parquet('mod_all.parquet'); R['h']=R.vy.abs(); r['h']=(r.Vy+35).abs(); r['px_'],r['py_']=r.sx,r.sy; r['o']=r.arm2; r['w']=1.; B=[0,20,60,100,150]
for nm,k in (('all places',lambda z:z.px_.abs()<9),('both < .4',lambda z:(z.px_.abs()<.4)&(z.py_.abs()<.4)),('one > .5',lambda z:np.maximum(z.px_.abs(),z.py_.abs())>.5)):
    for g,a in (('D second','D'),('A,C second','AC'),('B second','B')):
        f=lambda z,q:np.histogram(z.vax[q&z.o.isin(list(a))&k(z)],B,weights=z.w[q&z.o.isin(list(a))&k(z)])[0]
        for lab,c in (('doca<20 h<45',lambda z:(z.doca<20)&(z.h<45)),('doca 20-60 h<45',lambda z:z.doca.between(20,60)&(z.h<45))): x,y=f(r,c(r)),f(R,c(R)); print(nm,'|',g,'|',lab,x.astype(int),y.round(1),(x/y).round(2))
