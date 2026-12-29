"""tab.py -- captures (1.008-19.95 ms) and hard pulses (3-7 MeV, smeared not applied, xs weights) of Fe and Cu by part group, three targets -> parts.csv, parts_all.csv"""
import numpy as np,pandas as pd,json,re
H3='/media/ucla/work/ntof_pass2/holistic3/'; R2=H3+'ref3/room2/'; M='../metal/'
SET=(('none','npn'),('B4C','b4n'),('3He','nph'))
I=pd.concat([pd.read_csv(M+f'inv_{p}.csv').assign(per=p) for p,_ in SET]); I['root']=I.id.str.replace(r'#.*$','',regex=True)
G=I.groupby(['per','root']).agg(tag=('tag','first'),mat=('mat','first'),kg=('kg','sum'),d=('d_mean','mean'),dmin=('d_min','min')).reset_index()
def grp(n,tag,d):
    if n=='World': return 'air'
    if n.startswith('fluka_coll') or n.startswith('fluka_balls') or n=='fluka_shaft_collar': return 'collimator (floor shaft)'
    if n.startswith('fluka_dump'): return 'beam dump'
    if 'crane' in n or n.startswith('photo_crane'): return 'crane'
    if tag=='pipe' : return 'beam pipe'
    if tag=='concrete': return 'concrete'
    if tag in('pile_pb','pile_pe','lipe','stack'): return 'pile on the floor'
    if tag=='setup': return 'set-up'
    if tag in('cables','electronics','iron','aluminium','trays','bottles','other','plastics','pmts','collimator'): return tag+(' >1.3 m' if d>1300 else ' <1.3 m')
    return tag
A=[]
for per,s in SET:
    x=dict(np.load(R2+f'full_{s}.npz',allow_pickle=True)); nm=x['names'].astype(str)[x['nm']]; d=np.linalg.norm(np.c_[x['x'],x['y'],x['z']]-[-12,-35,-6],axis=1)
    q=(x['kind']==1); h=(x['e']>3)&(x['e']<7); D=pd.DataFrame(dict(name=nm,Z=x['Z'],w=x['w'],h=h,e=x['e'],arm=x['arm'],d=d))[q]
    P=D.groupby(['name','Z']).apply(lambda g:pd.Series(dict(hard=(g.w*g.h).sum(),v=((g.w*g.h)**2).sum(),n=g.h.sum(),step=(g.w*((g.e>1.8)&(g.e<2.4))).sum(),soft=(g.w*((g.e>1)&(g.e<1.75))).sum(),dcap=np.average(g.d,weights=g.w))),include_groups=False).reset_index()
    C=pd.DataFrame([(k.split('|')[0],int(k.split('|')[1]),k.split('|')[2],k.split('|')[3],v) for k,v in json.load(open(R2+f'cap_{s}.json')).items()],columns=['reg','Z','name','gmat','cap']).groupby(['reg','name','Z','gmat']).cap.sum().reset_index()
    X=C.merge(P,on=['name','Z'],how='outer').fillna({'cap':0,'hard':0,'v':0,'n':0,'step':0,'soft':0}); g=G[G.per==per].drop(columns='per'); X=X.merge(g,left_on='name',right_on='root',how='left'); X['per']=per
    X['tag']=X.tag.fillna('setup'); X['grp']=[grp(n,t,dd) for n,t,dd in zip(X.name,X.tag,X.d.fillna(0))]; A.append(X)
A=pd.concat(A); A.to_csv('parts_all.csv',index=False); pd.set_option('display.width',230); pd.set_option('display.max_rows',300)
print('totals',A.groupby('per')[['cap','hard','soft','step']].sum().round(0).to_string())
for z,t in((26,'Fe'),(29,'Cu')):
    B=A[A.Z==z]; T=B.groupby(['grp','per']).agg(cap=('cap','sum'),hard=('hard','sum'),v=('v','sum'),n=('n','sum')).reset_index(); T['e']=T.v**.5; T['per1e6']=T.hard/T.cap*1e6
    dc=B[B.per=='3He'].groupby('grp').apply(lambda g:np.average(g.dcap.fillna(0),weights=g.soft+1e-9),include_groups=False); K=G[(G.per=='3He')]
    print(t); print(T.pivot(index='grp',columns='per',values=['cap','hard','e','n','per1e6']).round(1).assign(d3He=dc.round(0)).to_string()); T.assign(el=t).to_csv(f'parts_{t}.csv',index=False)
print(A.groupby(['grp','per'])[['cap','hard','step']].sum().unstack().round(0).to_string())
print(A.groupby(['Z','per'])[['cap','hard']].sum().unstack().round(0).to_string())
