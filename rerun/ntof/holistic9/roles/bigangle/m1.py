import pandas as pd,numpy as np
D='/media/ucla/work/ntof_pass2/holistic6/ref6a/'; d=pd.read_parquet(D+'dcls.parquet');R=pd.read_parquet(D+'cls_mod.parquet'); SG={'DA':1,'DC':-1,'AB':1,'AD':-1,'CD':1,'CB':-1,'BA':-1,'BC':1}
B=[-300,-150,-100,-60,-45,-20,0,20,45,60,100,150,300]
def pr(z): z=z[z.vax<150]; o=np.where(z.t==z.pair.str[0],z.pair.str[1],z.pair.str[0]); z=z.assign(o=o,m2=z.c2*[SG[a+b] for a,b in zip(o,z.t)],m1=z.c1*[SG[a+b] for a,b in zip(z.t,o)]); return z
d=pr(d);R=pr(R); print(B)
for l in ('AD','CD','DA','DC','AB','CB','BA','BC'):
    for m in ('m2','m1'):
        s=lambda z:np.histogram(z[m][(z.t==l[0])&(z.o==l[1])],B,weights=z.w[(z.t==l[0])&(z.o==l[1])])[0]
        print(l[0]+'>'+l[1],'second line' if m=='m2' else 'trigger line','seen',s(d).astype(int),'exp',s(R).round(1))
