"""need.py -- claim 2 with the better field: atoms = (high-statistics straight-line fold) x (full transport / straight line, same source records) + scattered part of the in-beam run; fit of the late spectra; ratio outside / capsule, in which flux and cross-section scale cancel; expected none / 3He. -> need.csv"""
import os,pandas as pd,numpy as np; here=os.getcwd(); os.chdir('../b12ctr11')
import sys; sys.path[:0]=['.']; from lib11 import *; from scipy.optimize import nnls
D,Q,nb,_=load(SETS['prod']); C,Lc=cosm(); os.chdir(here)
EB=np.arange(3,13.1,1); f=nb*.037/Lc; L=D[(D.t>42)&(D.t<79)]; fr=ex(42,79); sp=lambda d,w,wt=None:np.histogram(d.E[(d.gE>WT)==bool(w)],EB,weights=None if wt is None else d.w[(d.gE>WT)==bool(w)])[0].astype(float)
Y=np.r_[sp(L,0)-f*sp(C,0),sp(L,1)-f*sp(C,1)]/Q/fr; V=(np.r_[sp(L,0),sp(L,1)]+1)/(Q*fr)**2; CLS=dict(plastic='bar',liquid='liquid',lsvessel='vessel',wall='wall'); S={}; P={}
for c in('caps','plastic','liquid','lsvessel','wall','chamber'):
    d,N=sim(c,seed=9); S[c]=np.r_[sp(d,0,1),sp(d,1,1)]/N; x=d[(d.E>3)&(d.E<7)]; P[c]=(x.w.sum()/N,(sum((x[k]>.5)*x.w for k in('pop','pn0','pn1')).sum()+sum((x[k]>.3)*x.w for k in('wop','wn0','wn1')).sum())/N)
F=pd.read_csv('fold_more.csv').set_index(['src','cls','xs']); E=pd.read_csv('edgecar.csv').set_index(['run','cls']); O=[]
for x in('talys','tendl'):
    cap=E.loc[('h','capsule'),x]+E.loc[('eh','capsule'),x]
    for src in('beamsim','sh','in'):
        A={}; AN={}; eA={}
        for c,v in CLS.items():
            tr=E.loc[('eh',v),x]/F.loc[('beamsim',c,x),'atoms']; A[c]=F.loc[(src,c,x),'atoms']*tr+E.loc[('h',v),x]; eA[c]=F.loc[(src,c,x),'boot']*tr
            AN[c]=F.loc[(src,c,x),'atoms']*E.loc[('en',v),x]/F.loc[('beamsim',c,x),'atoms']+E.loc[('n',v),x] if ('en',v) in E.index and ('n',v) in E.index else 0.
        A['chamber']=F.loc[(src,'chamber',x),'atoms']+3.4*(1 if x=='talys' else .7); X=sum(A[c]*S[c] for c in A); M=np.c_[S['caps'],X]; m=Y
        for _ in range(6): s=np.sqrt(V+(.05*m)**2); p,_r=nnls(M/s[:,None],Y/s); m=M@p
        j=slice(0,6); n0=X[j].sum(); nn=sum(AN[c]*S[c][j].sum() for c in AN); part=(P['caps'][1]*p[0]+p[1]*sum(P[c][1]*A[c] for c in A))/(P['caps'][0]*p[0]+p[1]*sum(P[c][0]*A[c] for c in A))
        O.append(dict(xs=x,field=src,bars_pred=A['plastic'],e=eA['plastic'],liq_pred=A['liquid'],e_liq=eA['liquid'],scale_needed=p[1],bars_needed=p[1]*A['plastic'],liq_needed=p[1]*A['liquid'],capsule=p[0],chi2=(((Y-m)/s)**2).sum(),caps_pred=cap,caps_meas_pred=p[0]/cap,out_over_caps=p[1]/(p[0]/cap),nowall_pred=n0,nowall_meas=Y[j].sum(),none_over_3He=nn/n0,partners=100*part))
O=pd.DataFrame(O); O.to_csv('need.csv',index=False); pd.set_option('display.width',250); pd.set_option('display.max_columns',30); print(O.round(2).T.to_string())
