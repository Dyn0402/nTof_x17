"""hard.py -- method 2: own-arm triggers whose plastic signal is above the end of the neutron-capture gammas (EMIN MeV, 12B scale of role scint).  Only 12B electrons and cosmics are left, so the particle mix is known.
Late slices (25-76 ms) fix two components, 12B exp(-t/29.14 ms) and constant cosmics, for the triggers and for the tracks.  eff_f = track fraction / expected fraction; eff_k = rate of tracked triggers (live-time corrected) / expected; n/exp = triggers / expected (1 = no pile-up or capture leak)."""
from lib import *; from sept26_prelim_analysis import pass1_tracks as P
MV={'A':(119.0/3.17,120.0/2.93),'C':(160.4/2.10,158.4/2.41)}; TAU=29.14
LF=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/r4/cal/live_fraction.csv'); LF=LF[LF.runs=='82-162']
def run(EMIN,EMAX,parity=None):
    N=[];ed=np.r_[1,2,3,4,5,6,7,8,9,10,11,12,13,14,16,18,20,22,25,28,32,36,40,45,50,55,60,65,70,74.]
    npul={0:0,1:0}
    for s in SUBS:
        if RUN[s]<84 or (parity is not None and odd(s)!=parity): continue
        t=pq.read_table(f'cache/t/{s}.parquet',columns=['ev','ms','ded','b','trig_A','trig_C','pmv_A','pb_A','pmv_C','pb_C','wmv_A','wmv_C']).to_pandas(); k=pq.read_table(f'cache/k/{s}.parquet',columns=['ev','arm','gated','dca_source_mm','t_arr_ns','point_like']).to_pandas(); k=k[k.gated&~k.point_like]
        for c in (0,1): npul[c]+=t.b[t.ded==bool(c)].nunique()
        for a in 'AC':
            g=t[t['trig_'+a]&(t['pb_'+a]>=0)]; e=g['pmv_'+a]/np.array(MV[a])[g['pb_'+a]]; g=g[(e>EMIN)&(e<EMAX)&(g['wmv_'+a]<(90 if a=='A' else 125))]; tr=g.ev.isin(k.ev[(k.arm==a)&(k.dca_source_mm<40)&(k.t_arr_ns.abs()<180)])
            for c in (0,1): m=g.ded==bool(c); N.append((a,c,np.histogram(g.ms[m],ed)[0],np.histogram(g.ms[m&tr],ed)[0]))
    R=[]
    for a in 'AC':
        for c in (0,1):
            n=sum(x[2] for x in N if x[:2]==(a,c)).astype(float); k=sum(x[3] for x in N if x[:2]==(a,c)).astype(float); l=LF[LF.cls==('ded' if c else 'par')]; mid=(ed[1:]+ed[:-1])/2; w=np.diff(ed); lv=np.array([l.live_fraction[np.minimum(np.searchsorted(l.hi_ms,m+1e-9),len(l)-1)] if 0 else l.live_fraction[(l.lo_ms<=m)&(l.hi_ms>m)].iloc[0] for m in mid]); live=npul[c]*w*1e-3*lv
            late=mid>25; B=np.c_[TAU/w*(np.exp(-ed[:-1]/TAU)-np.exp(-ed[1:]/TAU)),np.ones(len(w))]*live[:,None]
            def fit(y): W=1/np.sqrt(np.maximum(y[late],1)); q,*_=np.linalg.lstsq(B[late]*W[:,None],y[late]*W,rcond=None); C=np.linalg.inv((B[late]*W[:,None]).T@(B[late]*W[:,None])); return B@q,np.sqrt(np.einsum('ij,jk,ik->i',B,C,B)),((y[late]-B[late]@q)**2*W**2).sum()
            en,sn,x1=fit(n); ek,sk,x2=fit(k)
            for i in range(len(w)):
                f=k[i]/max(n[i],1); F=ek[i]/en[i]; R.append(dict(arm=a,ded=c,lo=ed[i],hi=ed[i+1],n=n[i],k=k[i],n_exp=n[i]/en[i],eff_f=f/F,err_f=np.sqrt(max(f*(1-f),.01)/max(n[i],1))/F,eff_k=k[i]/ek[i],err_k=np.sqrt(max(k[i],1)/ek[i]**2+(sk[i]/ek[i])**2),chi2n=x1,chi2k=x2))
    return pd.DataFrame(R)
if __name__=='__main__':
    for a in ((8.,11.),(9.,12.)):
        R=run(*a); R.to_csv(f'hard_{int(a[0])}.csv',index=False); print(a); print(R[R.lo<30].round(3).to_string())
