"""lowq.py block cutvar cutmax -- the comparison of comp.py inside a sub-sample (exploratory, not in the fixed list)"""
import sys; src=open('/media/ucla/work/ntof_pass2/holistic3/second/comp.py').read(); BL_,cv,lo,hi=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]); sys.argv=['x',BL_]
src=src.replace("S_[nm]=add(p,a)","S_[nm]=(lambda z:z[z[cv].between(lo,hi)])(add(p,a).assign(qsum=lambda z:z.q1+z.q2,adt=0. if 'dt' not in p else abs(p.dt)))").replace("O.per1e5[a,'off']/len(m)","O.per1e5[a,'off']/len(M[M.arm==a])").replace("/len(rp)","/len(rp)").replace("to_csv(S+f'comp_{BL}.csv'","to_csv(S+f'comp_sub.csv'")
exec(src)
