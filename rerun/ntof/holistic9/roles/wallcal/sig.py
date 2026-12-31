from fit import *
for a in 'ABCD':
    d=sel(a); d=d[d.blk%2==1]; print(a,{s:list((fit(d,a,25,s).groupby('grp').LL.first()*1e4).round(0)) for s in (6,8,10,12,14,17)},flush=True)
