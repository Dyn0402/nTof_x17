import os; os.chdir('/media/ucla/work/ntof_pass2/holistic4/pairs2')
from simlib import *
X3='/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/'; nb=lambda j:~((j.arm1+j.arm2==5)|(j.arm1+j.arm2==1))
for k,b in (('12B',[X3+x for x in ('B2_1','pubd_1','meas_1','meas_2','drawn_1','drawn_2','A2_1')]+runs('b12_*')),('Al',runs('al_*'))):
    j=twoarm(read(b)[0]); j=j[nb(j)].reset_index(drop=True); r={}
    for s in (0.,.043):
        for nm in ('AD','CD','AB','BC'):
            m=smear(j,'cos',s,rep=40,names=nm); m['w']*=j.h.to_numpy()[m.k]; q=(m.open>30)&(m.open<=140); r[s,nm]=(m.w[m.sig&q].sum(),m.w[m.sb].sum())
    print(k,len(j),{nm:'signal %.1f -> %.1f, ring30-60 %.1f -> %.1f'%(r[0.,nm][0],r[.043,nm][0],r[0.,nm][1],r[.043,nm][1]) for nm in ('AD','CD','AB','BC')})
for k in ('x17t','x17p'):
    d,N=read(runs(k+'_*'),seed=7); j=twoarm(d); e=np.array([.616,.141,.955,.837])
    for s in (0.,.043):
        m=smear(j,'cos',s,rep=20); w=m.w*(j.h*e[j.arm1]*e[j.arm2]).to_numpy()[m.k]*1e3/N*m.sig; ac=(j.arm1+j.arm2==5).to_numpy()[m.k]; print(k,'extra',s,'A-C %.2f all %.2f; A-C in 129.1-164.5: %.2f'%(w[ac].sum(),w.sum(),w[ac&(m.open>129.1)&(m.open<=164.5)].sum()))
g=np.random.default_rng(2); n=400000; G=lambda k:g.gamma(k+.5,1,n)
nl=G(21)-.43-.40-.25; S=(G(240)-7.4-4)/(G(263)-36.1-.2); al=np.clip(2.1*(1+.5*g.normal(size=n)),0,None)
for nm,m in (('12B only, live .547',nl*.543+.86),('12B only, live .627',nl*.61+.86),('side-band scale + corrected Al',nl*S+.86+al)): p=g.poisson(np.clip(m,.01,None)); print(nm,'%.1f +- %.1f, p(<=7) %.4f'%(m.mean(),m.std(),(p<=7).mean()))
