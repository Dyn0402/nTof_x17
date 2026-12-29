"""oldmode.py -- old mode of the patched scint_cal.py against the file of origin/main: every public function, bit by bit"""
import importlib.util,sys,numpy as np,os
def ld(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
A=ld('orig',f'{sys.argv[1]}/ntof_calorimetry/scint_cal.py'); B=ld('new',f'{sys.argv[2]}/ntof_calorimetry/scint_cal.py'); B.use('old')
E=np.linspace(0,15,3001); M=np.linspace(0,2000,4001); n=0
def eq(x,y,w):
    global n; n+=1; assert np.array_equal(np.asarray(x),np.asarray(y),equal_nan=True),w
for b in A.P.index:
    eq(A.plastic_mV(E,b),B.plastic_mV(E,b),b); eq(A.plastic_mV(3.,b),B.plastic_mV(3.,b),b)
    for x,y in zip(A.plastic_MeV(M,b),B.plastic_MeV(M,b)): eq(x,y,b)
    eq(A.smear_mV(E,b,np.random.default_rng(5)),B.smear_mV(E,b,np.random.default_rng(5)),b); eq(A.edge(b),B.edge(b),b)
for g in A.W.index:
    for x,y in zip(A.wall_MeV(M,g),B.wall_MeV(M,g)): eq(x,y,g)
    eq(A.smear_wall_mV(E,g,np.random.default_rng(5)),B.smear_wall_mV(E,g,np.random.default_rng(5)),g)
    for r in(None,100,145,160): eq(A.edge('W'+g,r),B.edge('W'+g,r),g)
r=np.random.default_rng(1); e=r.uniform(0,9,(50000,2)); w=r.uniform(0,2,(50000,4))
for a in 'ABCD':
    for k in(None,100,145):
        for x,y in zip(A.triggers(e,w,a,np.random.default_rng(7),run=k),B.triggers(e,w,a,np.random.default_rng(7),run=k)): eq(x,y,a)
b='B1'; r=A.P.loc[b]; print(n,'comparisons identical;  test formula off by',A.plastic_mV(3.,b)/(r.k*3*A.LE/(1+r.c*3*A.LE))-1)
