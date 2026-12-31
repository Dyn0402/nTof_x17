import pandas as pd,numpy as np; pd.set_option('display.width',220)
d=pd.read_parquet('in.parquet'); d=d[~d.pair.isin(['AC','BD'])&d.good&d.tok]; d=d.sort_values('mv2',ascending=False).drop_duplicates(['f','pid']); d['lab']=d.arm1+'>'+d.arm2; d['h']=(d.Vy+35).abs(); R=pd.read_parquet('mod_all.parquet'); R['lab']=R.t+'>'+R.o; R['h']=R.vy.abs(); d['w']=1.; print('all',len(d),R.w.sum())
DB=[0,10,20,40,60,100,200]; G={'D second':['A>D','C>D'],'A,C behind D':['D>A','D>C'],'B trigger':['B>A','B>C'],'B second':['A>B','C>B']}
for k,l in G.items():
    for nm,f in (('doca (height<45,vax<350)',lambda z:np.histogram(z.doca[(z.h<45)&(z.vax<350)],DB,weights=z.w[(z.h<45)&(z.vax<350)])[0]),('vax, doca 20-60',lambda z:np.histogram(z.vax[(z.h<45)&z.doca.between(20,60)],[0,20,60,100,150,200,350],weights=z.w[(z.h<45)&z.doca.between(20,60)])[0]),('height 45-150, doca<20, vax',lambda z:np.histogram(z.vax[z.h.between(45,150)&(z.doca<20)],[0,20,60,100,150,200,350],weights=z.w[z.h.between(45,150)&(z.doca<20)])[0])):
        a,b=f(d[d.lab.isin(l)]),f(R[R.lab.isin(l)]); print(k,nm,a.astype(int),b.round(1),(a/b).round(2),'sum %.2f'%(a.sum()/b.sum()))
