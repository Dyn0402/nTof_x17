"""coint.py -- same-arm bar-bar share of hard pulses against time, data and G4 -> coint.csv"""
import sys,io,contextlib
src=open('coin.py').read(); OUT=[]
for a,b in((1.01,3.),(3.,6.),(6.,11.),(11.,20.)):
    s=src.replace("T0,T1=1.01,11.","T0,T1=%g,%g"%(a,b)).split("if __name__")[0]+"\nfor per in('none','B4C','3He'): mcshare(loadmc(per),'G4',per)\n"
    ns={}; 
    with contextlib.redirect_stdout(io.StringIO()): exec(s,ns)
    q=ns['pd'].DataFrame(ns['R']); q['t0']=a; OUT.append(q)
import pandas as pd
q=pd.concat(OUT); q.to_csv('coint.csv',index=False); q['v']=(q.share*100).round(2).astype(str)+'+-'+(q.err*100).round(2).astype(str); print(q.pivot(index=['cl','g','src','per'],columns='t0',values='v').to_string())
