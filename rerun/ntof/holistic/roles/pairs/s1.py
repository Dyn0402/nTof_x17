from lib import *; import json
W='/media/ucla/work/ntof_pass2/g4lib2/b12_digi/'; st=json.load(open(W+'strata.json')); print(st)
S=pd.read_parquet(W+'steps.parquet'); print(S.describe().T.to_string()); 
R=pd.read_parquet(W+'b12_A.parquet'); print(len(R),R.file.value_counts().to_dict()); print(R.iloc[0].drop('tracks_json').to_string()); print(R.tracks_json.iloc[0][:1500]); print(R.event_id.nunique())
r=R[['x_p0','y_p0','u_mesh','v_mesh','x_tan_theta','y_tan_theta','tan_u','tan_v']].dropna(); print(r.corr().round(2).to_string()); print((r.x_p0+r.u_mesh).describe(),(r.x_p0-r.u_mesh).describe(),(r.y_p0-r.v_mesh).describe(),(r.y_p0+r.v_mesh).describe())
print(pd.read_parquet(W+'b12_A_lep.parquet').head())
