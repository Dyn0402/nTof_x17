"""accept.py -- acceptance(arm, t, protons, run, x, y, tanx, tany): probability that a track lies on working channels after the flash.  Replaces acc_blocked.csv (run 145 only).

    from accept import Acceptance
    A = Acceptance()                                   # reads recovery_table.csv, run_scale.csv, hall.csv next to this file
    p, err = A('A', t_ms, protons, run, x, y, tanx, tany)          # protons in 1e10 or absolute; x, y = x_local, y_local [mm]; tanx, tany of the tables

A strip works at time t with probability L(ln(t / (T_c s_run g)) / S_c): T_c = recovery time of the strip for this pulse type (median of the campaign, at half of the late pick-up),
s_run = scale of the run, g = factor of the single pulse (rms sd_g).  A track is accepted when in both views >= 3 strips and >= half of the strips in its 28 mm column work.
err = from the scale of the run (sd_s), the strip-to-strip scatter between runs, and the definition (half pick-up against 0.25 / 0.7), added in quadrature.
Only two proton numbers exist in the data (4.1e12, 8.4e12); in between the logarithm of T is interpolated, outside [3.5e12, 9e12] nan is returned.  Beam runs 79-162 at the production voltages only."""
import numpy as np,pandas as pd,os
H=os.path.dirname(os.path.abspath(__file__)); GAP,EDGE=28.,.8; I0,I1=405.,840.
GH=np.polynomial.hermite_e.hermegauss(5); GX,GW=GH[0],GH[1]/GH[1].sum()
class Acceptance:
    def __init__(s,table=None,scale=None):
        d=pd.read_csv(table or H+'/recovery_table.csv'); s.V={}
        for (a,p),q in d.groupby(['arm','view']):
            q=q.sort_values('pos'); s.V[a,p]={k:q[k].to_numpy(float) for k in ('pos','lnT_ded','lnT_par','S_ded','S_par','lnT_lo_ded','lnT_lo_par','lnT_hi_ded','lnT_hi_par','sd_ded','sd_par','live')}
        r=pd.read_csv(scale or H+'/run_scale.csv'); s.R={(a,c,int(k)):(v,e) for a,c,k,v,e in zip(r.arm,r.cls,r.run,r.lns,r.sd)}; s.R0={(a,c):(np.average(q.lns),max(q.lns.std(),.03)) for (a,c),q in r.groupby(['arm','cls'])}; s.sg={(a,c):q.sd_g.median() for (a,c),q in r.groupby(['arm','cls'])}
    def _view(s,a,p,lt,f,pos,tan,which):
        v=s.V[a,p]; t=np.asarray(tan); lo=np.minimum(pos,pos-t*GAP)-EDGE; hi=np.maximum(pos,pos-t*GAP)+EDGE; i0=np.searchsorted(v['pos'],lo); i1=np.searchsorted(v['pos'],hi,'right'); K=max(int((i1-i0).max(initial=1)),1); j=i0[:,None]+np.arange(K); ok=(j<i1[:,None]); j=np.minimum(j,len(v['pos'])-1); ok&=v['live'][j]>0
        k={'mid':'lnT_','lo':'lnT_lo_','hi':'lnT_hi_'}[which]; T=v[k+'par'][j]*(1-f[:,None])+v[k+'ded'][j]*f[:,None]; S=v['S_par'][j]*(1-f[:,None])+v['S_ded'][j]*f[:,None]; S=np.sqrt(S**2+(v['sd_ded'][j]/1.7)**2); n=ok.sum(1); need=np.maximum(np.minimum(3,n),np.ceil(.5*n-1e-9)).astype(int); O=[]
        for l in lt:
            P=np.where(ok,1/(1+np.exp(-np.clip((l[:,None]-T)/S,-30,30))),0); D=np.zeros((len(P),K+1)); D[:,0]=1
            for c in range(K): q=P[:,c:c+1]; D[:,1:]=D[:,1:]*(1-q)+D[:,:-1]*q; D[:,:1]*=1-q
            O.append(np.where(n>0,(D*(np.arange(K+1)[None]>=need[:,None])).sum(1),0))
        return np.array(O)
    def __call__(s,arm,t,protons,run,x,y,tanx,tany,error=True):
        arm,t,I,run,x,y,tx,ty=np.broadcast_arrays(np.atleast_1d(arm).astype(str),*[np.asarray(q,float) for q in (t,protons,run,x,y,tanx,tany)]); I=np.where(I>1e6,I/1e10,I); P=np.full(len(t),np.nan); E=P.copy(); good=np.isfinite(t+I+x+y+tx+ty)&(t>0)&(I>350)&(I<900)
        P[arm=='B']=1; E[arm=='B']=0
        for a in np.unique(arm[good&np.isin(arm,['A','C','D'])]):
            for lo in range(0,len(t),20000):
                m=np.flatnonzero(good[lo:lo+20000]&(arm[lo:lo+20000]==a))+lo
                if not len(m): continue
                f=np.clip(np.log(I[m]/I0)/np.log(I1/I0),0,1); sc=np.array([[s.R.get((a,c,int(r)),s.R0[a,c]) for c in ('par','ded')] for r in run[m]]); ls=sc[:,0,0]*(1-f)+sc[:,1,0]*f; es=sc[:,0,1]*(1-f)+sc[:,1,1]*f; sg=s.sg[a,'par']*(1-f)+s.sg[a,'ded']*f; l0=np.log(t[m])-ls
                def calc(w,dl): L=[l0+dl-sg*z for z in GX]; return GW@(s._view(a,'x',L,f,x[m],tx[m],w)*s._view(a,'y',L,f,y[m],ty[m],w))
                p=calc('mid',0); P[m]=p
                if error: E[m]=np.sqrt(((calc('mid',es)-calc('mid',-es))/2)**2+((calc('lo',0)-calc('hi',0))/2)**2)
        return P,E
