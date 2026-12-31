from fit import *
on=I0[(gI>1785.17e6)&(gI<1786.35e6)]; print('proton rate in units of 1.8e12/s: mean over 1-min bins with beam',on[on>0].mean().round(2),'median',np.median(on[on>0]).round(2),'q90',np.quantile(on[on>0],.9).round(2))
R=pd.read_csv('../gainmem/ser.csv'); R=R[R.w==600]; R['cos']=R.smp=='off'; R=R[(R.n>=30)&(R.u>1785.14e6)&(R.u<1786.35e6)]; R['r']=R['0.5']; R['e']=np.hypot(R.e,.01)
S=S[S.u<1786.35e6]
for a in 'ACD':
    for nm,s in (('mine',S),('theirs',R)):
        q=s[s.arm==a]
        for cc in (['P'],['P','Tm2'],['P','To','He'],['P','Tm2','To'],['P','Tm2','To','He','H']):
            x,k,t,A,e=scan(q,design(q,cc)); f=k/(k+1/t); print(a,nm,'+'.join(cc),f'{x:.0f}/{len(q)} k {k} T {t} A {A:.3f} loss {1-np.exp(-A*f):.3f}',end=' | ')
        print()
