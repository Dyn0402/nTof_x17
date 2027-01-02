"""repro.py -- 1.008-20 ms against 273.7 / 399.9 / 1210.7"""
from common import *
for tg,rs,ref in(('none',(224345,),273.7),('none',(224346,),273.7),('B4C',(224450,),399.9),('3He',(224457,),1210.7),('none',None,273.7),('B4C',None,399.9),('3He',None,1210.7)):
    D=load(tg,rs); 
    if not D: continue
    for c in(None,0,1):
        N,Q,nb=count(D,[1008.,20000.],cls=c)
        if Q==0: continue
        b=bg(tg,[1008.,20000.],nb,Q)[0]; x=N.sum()/Q-b; print(tg,list(D),{None:'all',0:'par',1:'ded'}[c],'bunches',nb,'Q %.0f'%Q,'raw %.1f bg %.1f -> %.1f +- %.1f  ratio to reference %.3f'%(N.sum()/Q,b,x,N.sum()**.5/Q,x/ref),'bars',(N[:,0]/Q).round(1))
