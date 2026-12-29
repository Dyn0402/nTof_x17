"""lib.py -- classes of the two-chamber pairs. dT is y(first letter) - y(second letter) minus the zero of the pair."""
import numpy as np,pandas as pd
PAIRS=['AC','BD','AB','AD','BC','CD']; ZERO=dict(AC=14.22,BD=-12.42,AB=22.,AD=10.,BC=-8.5,CD=-6.); OPP=('AC','BD'); WIN=8.; OFF=(150.,600.); TW=[(8,12),(12,26),(26,76)]
def load():
    d=pd.read_parquet('cache/pairs_beam.parquet'); s=np.where(d.arm1<d.arm2,-1,1); z=d.pair.map(ZERO); d['T']=s*d.dT-z; d['late']=-s*d['T']   # late: time of arm Y after arm X
    d['late']=(d.y2-d.y1)+np.where(d.arm1<d.arm2,z,-z); tY=d.t_arr_ns2; e=np.sqrt(d.t_arr_err_ns2.fillna(60)**2+20**2); d['tok']=((tY-d.late).abs()<2.5*e)|(d.arm2=='B')
    d['w']=np.select([(d.ms>=a)&(d.ms<b) for a,b in TW],[0,1,2],-1); d['base']=(d.doca<20)&(d.vy.abs()<45); d['sig']=d.base&(d.vax<20); d['sb']=d.base&d.vax.between(30,60)
    d['inn']=(d.late.abs()<WIN)&d.tok; d['off']=d.late.between(*OFF)&d.tok; return d
