import pandas as pd,numpy as np,glob
def off():
    C=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('cosmics_*.parquet'))]); nb=C.groupby('ntof').nb.first().sum(); S=C[['s0','s1','s2','s3']].to_numpy(); C=C.assign(w=S.max(1),g=S.argmax(1),p=C[['p1','p2']].max(axis=1),bar=np.where(C.p1>C.p2,1,2),a=C.arm); C=C[(C.w>20)&(C.p>90)]; return C[['a','g','w','p','bar','l','s0','s1','s2','s3','p1','p2']].to_records(index=False),nb*78.1
