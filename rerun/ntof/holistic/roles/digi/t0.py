from dgc import *
for a in 'AC':
    r=pd.read_parquet(O+f'out/{a}_000.parquet'); r['n']=[len(good(c)) for c in r.cand]; print(a,r.groupby('kind').n.agg(['size',lambda x:(x>=1).mean()]).round(3).T.to_string(),r.ov.nunique(),len(r.cand.iloc[0] or ''))
