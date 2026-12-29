import sys; from sl import *
R=pd.read_csv(sys.argv[1]); T=NEW
R['c0']=[T.c[b] for b in R.bar]; R['b0']=[T.b[b] for b in R.bar]; R['s4b']=R.k/(1+R.c*4.05)/[T.k[b]/(1+T.c[b]*4.05) for b in R.bar]; R['s1']=R.k/(1+R.c)/[T.k[b]/(1+T.c[b]) for b in R.bar]; R['s22']=R.k/(1+R.c*2.2)/[T.k[b]/(1+T.c[b]*2.2) for b in R.bar]; R['s8']=R.k/(1+R.c*8)/[T.k[b]/(1+T.c[b]*8) for b in R.bar]
for m in('scale_c','scale_c_b'): print(m); print(R[R.model==m][['bar','fit','chi2','chi2_other','N','c0','c','b0','b','s1','s22','s4b','s8']].round(3).to_string(index=False))
