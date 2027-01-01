"""hardp.py -- neighbour plastics > 2.5 MeV per 100 tags for cascades (coinc10 library) against the data: how many crossing electrons of the late kind fit into the early sample"""
import os,sys,pickle; os.chdir('/media/ucla/work/ntof_pass2/holistic10/coinc10'); sys.path.insert(0,'.'); import numpy as np; from model import *; import model
import io
_d=pickle.dump; pickle.dump=lambda o,f:None                 # never write into coinc10
_o=open
def op(f,m='r',*a,**k): return io.BytesIO() if str(f)=='cas.pkl' and 'w' in m else _o(f,m,*a,**k)
model.open=op
from cmpa import v9,V
m=Model('3he'); cl=m.pt.cl.to_numpy(); nm=list(V); iP=nm.index('P nb >2.5')
for lab,z,c in [(s,z,c) for s,z in(('Cl',17),('S',16),('Ti',22),('K',19),('Fe',26),('Cu',29),('Al',13),('Ca',20)) for c in('near','mid')]: n,B,S=m.mix(z,cl==c); x,b=shares(n,B+S,100); x,b=100*v9(x),100*v9(b); print(lab,c,'P nb >2.5: %.3f+-%.3f  all %.2f'%(x[iP],b[:,iP].std(),x.sum()))
