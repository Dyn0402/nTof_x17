from dgc import *
t=pd.read_parquet(O+'truth_A.parquet'); print(t.columns.tolist()); r=pd.read_parquet(O+'out/A_000.parquet'); s=pd.read_parquet(O+'sel_A.parquet').set_index('key'); x=pd.read_parquet(O+'steps_A.parquet'); k=x.key.to_numpy()
r['n']=[len(good(c)) for c in r.cand]
for kd in ('lone_r','lone_p','near'):
    for q in r[r.kind==kd].head(9).itertuples():
        i,j=np.searchsorted(k,[q.key,q.key+1]); e=x.iloc[i:j]; g=e.groupby('trackID').agg(w0=('w','min'),w1=('w','max'),e=('edep','sum'),ke=('ke','max'),du=('u',np.ptp),dv=('v',np.ptp),u=('u','median'),v=('v','median'),t=('time','min')); g=g[g.w1-g.w0>3]
        print(kd,q.n,s.loc[q.key,['P','Wl','ext2','up']].tolist(),[(c['plane'],c.get('track_id'),bool(c.get('track_gated')),round(c['p0'],1),round(c['tan_theta'],2),c['n_strips'],c['n_flagged_strips']) for c in json.loads(q.cand or '[]')]); print(g.round(2).to_string(header=False))
