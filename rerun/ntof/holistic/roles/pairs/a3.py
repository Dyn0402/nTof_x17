from lib import *
B=pd.read_parquet('cache/pairs_beam.parquet'); C=pd.read_parquet('cache/pairs_cosmic.parquet')
nB=pd.read_parquet('cache/counts_beam.parquet'); nC=pd.read_parquet('cache/counts_cosmic.parquet'); pd.set_option('display.width',220)
bt=[-2000,-400,-300,-200,-150,-100,-60,-30,0,30,60,100,150,200,300,400,2000]
for a in 'ACD':
    b=B[(B.arm==a)&(B.ms>=25)]; c=C[C.arm==a]; NB=((nB.arm==a)&(nB.ms>=25)).sum(); NC=(nC.arm==a).sum()
    t=pd.DataFrame({'beam':np.histogram(b.t02-b.t01,bt)[0]/NB*1e5,'cosm':np.histogram(c.t02-c.t01,bt)[0]/NC*1e5}); 
    for lab,m in (('sep<24',b.sep<24),('24-80',(b.sep>=24)&(b.sep<80)),('>80',b.sep>=80)): t[lab]=np.histogram((b.t02-b.t01)[m],bt)[0]/NB*1e5
    t.insert(0,'dt0',[f'{x}..{y}' for x,y in zip(bt,bt[1:])]); print(a,NB,len(b),NC,len(c)); print(t.round(1).to_string(index=False))
