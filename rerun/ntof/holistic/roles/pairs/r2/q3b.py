"""r2/q3b.py -- response per truth stratum from digitised 12B and digitised captures, then the folded prediction for captures and 12B with throws of the edges and the response -> q3_prediction.csv"""
from q3 import *; from sim_pred import ok; import warnings; warnings.filterwarnings('ignore')
D=W/'g4lib2/b12_digi'; st=json.load(open(D/'strata.json')); NEV={'lone':4000,'pair':2123,'near':1500}
def trk(js):
    by={}
    for c in json.loads(js): by.setdefault(c[1],{})[c[0]]=c
    return [(v['x'][2],v['y'][2],v['x'][3],v['y'][3]) for v in by.values() if len(v)==2 and v['x'][4] and v['y'][4] and abs(v['x'][3])<.5 and abs(v['y'][3])<.5]
def nmatch(T,e):          # distinct true electrons matched at the mesh plane within 10 mm
    m=set()
    for x,y,tx,ty in T:
        d=np.maximum(abs(199.4-x-e.um.to_numpy()),abs(y-199.4-e.vm.to_numpy())); i=d.argmin()
        if d[i]<10: m.add(int(i))
    return len(m)
RESP=[]; X=pd.read_parquet(H+'cache/sim_tracks.parquet'); X=X[X.dist<10]
for a in 'AC':
    e=X[X.arm==a].groupby(['file','eventID']).match.nunique()
    for k in NEV: n1=(e[k]>=1).sum() if k in e.index.get_level_values(0) else 0; RESP.append(dict(arm=a,sample='12B',kind=k,N=NEV[k],one=n1,two=int((e[k]>=2).sum())))
    # cut factor: gated + tan only against all cuts, on 12B
    R=pd.read_parquet(D/f'b12_{a}.parquet',columns=['file','eventID','tracks_json']); c2={k:0 for k in NEV}
    for k,eid,js in R.itertuples(index=False): c2[k]+=len(trk(js))>=2 if isinstance(js,str) else 0
    f2=sum(st[k]/NEV[k]*c2[k] for k in NEV); 
    al=pd.read_parquet(H+'cache/sim_tracks.parquet'); al=al[al.arm==a].groupby(['file','eventID']).size(); f1=sum(st[k]/NEV[k]*(al[k]>=2).sum() for k in NEV if k in al.index.get_level_values(0)); print(a,'all-cut / gated-only two-track (12B, noise tracks included)',round(f1/f2,3))
L,_=G.load(W/'g4lib2/parts_lib'); q=prep(L); q['src']=np.where(q.cap.astype(str).str.contains('elsewhere'),'elsewhere','capsule'); DIR=[]
for a in 'AC':
    f=strata(q[q.arm==A4[a]],a); d=pd.read_parquet(W/f'g4_sim/g4_{a}_ear2_g3163d6b_pass2.parquet',columns=['file','eventID','tracks_json']); f=f.reset_index(); f['file']=f.file.astype(str); j=f.merge(d,left_on=['file','event'],right_on=['file','eventID']); E1=dict(list(q[q.arm==A4[a]].assign(file=lambda z:z.file.astype(str)).groupby(['file','event'])))
    j['m']=[nmatch(trk(js),E1[fl,ev]) if isinstance(js,str) else 0 for fl,ev,js in j[['file','event','tracks_json']].itertuples(index=False)]
    print(a,'digitised captures that pass the edges',len(j),'>=1 matched',(j.m>=1).sum(),'>=2',(j.m>=2).sum(),j.groupby('kind').m.agg([('n','size'),('one',lambda s:(s>=1).sum()),('two',lambda s:(s>=2).sum())]).to_dict('index'))
    for k,g in j.groupby('kind'): RESP.append(dict(arm=a,sample='capture',kind=k,N=len(g),one=(g.m>=1).sum(),two=(g.m>=2).sum()))
RESP=pd.DataFrame(RESP); print(RESP.to_string()); RESP.to_csv(H+'r2/q3_response.csv',index=False)
