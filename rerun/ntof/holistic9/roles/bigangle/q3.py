import pandas as pd,numpy as np; pd.set_option('display.width',220)
d=pd.read_parquet('in.parquet'); d=d[~d.pair.isin(['AC','BD'])&d.good&d.tok]; d=d.sort_values('mv2',ascending=False).drop_duplicates(['f','pid']); d['lab']=d.arm1+'>'+d.arm2
d['g2']=(d.miss2<40)&(d.gt2.abs()>1.2); d['g1']=(d.miss1<40)&(d.gt1.abs()>1.2)&~d.g2; d['cls']=np.where(d.g2,'line1 thru Y',np.where(d.g1,'line2 thru X','rest'))
print(pd.crosstab(d.lab,d.cls)); print('min miss 3D hist (0-10..100-)',np.histogram(d[['miss1','miss2']].min(axis=1),np.arange(0,161,10))[0])
R=pd.read_parquet('mod_all.parquet'); R['lab']=R.t+'>'+R.o; e=R.groupby('lab').w.sum(); r=d[d.cls=='rest']; n=r.groupby('lab').size(); print(pd.DataFrame(dict(rest=n,model=e.round(1),ratio=(n/e).round(2))).T.to_string())
# offsets of each line in x and y from capsule axis for the rest, by arm
B=[-1e9,-150,-100,-60,-45,-20,20,45,60,100,150,1e9]
def of(z,i,model=False):
    return z['c'+i]
CAP=np.array([-12.2,-35.,-5.7]);AX=np.array([-.082,1.,.097]);AX/=np.linalg.norm(AX)
for i in '12':
    P,D=r[[f'p0_{x}{i}' for x in 'xyz']].to_numpy(float),r[[f'd_{x}{i}' for x in 'xyz']].to_numpy(float); m=np.cross(D,AX); m/=np.linalg.norm(m,axis=1)[:,None]; r=r.assign(**{'c'+i:((P-CAP)*m).sum(1)}); q=(((CAP-P)*D).sum(1)); r=r.assign(**{'h'+i:(P+q[:,None]*D)[:,1]-CAP[1]})
r.to_parquet('rest.parquet')
for l in ('D>A','D>C','A>D','C>D','A>B','C>B','B>A','B>C'):
    a=r[r.lab==l]; b=R[R.lab==l]; 
    for i in '12': print(l,'line',i,np.histogram(a['c'+i],B)[0],np.histogram(b['c'+i],B,weights=b.w)[0].round(1))
