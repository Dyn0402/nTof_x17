"""final.py -- corrected hard-pulse rates, trust flags, data_time.csv, summary.csv"""
from common import *; from t2 import counts
OUTD='/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/holistic11/roles/data11/'; S=np.load('gains.npz'); PU=np.load('pu.npz'); G0=dict(S); II=(.59,1.2134); R=[]; BARR=[]; DB=.015
NT=len(TB)-1; EARLY=TB[:-1]<2400
TG=[t for t in RUNS if f'a_{t}_fit' in PU and __import__('os').path.exists(f'c3_{t}.csv')]
for tg in TG:
    D=load(tg); nd={}
    for c in(0,1):
        cn={}
        for md in('nog','mul','add'): cn[md]=counts(D,tg,md,c)
        N,Q,nb=cn['mul']; b=bg(tg,TB,nb,Q)
        import t2; g0=G0['g_'+tg]; t2.S={('g_'+tg):g0*(1+DB)}; up=counts(D,tg,'mul',c)[0].sum(0); t2.S={('g_'+tg):g0*(1-DB)}; dn=counts(D,tg,'mul',c)[0].sum(0); HI=np.load(f'hi2_{tg}.npz')['g']; HI=np.where(np.isfinite(HI),HI,1.); t2.S={('g_'+tg):np.where(EARLY,HI,g0)}; hi=counts(D,tg,'mul',c)[0].sum(0)/Q-b; t2.S=G0
        y={m:cn[m][0].sum(0)/Q-b for m in cn}; mid=.5*(y['mul']+y['add']); sg=np.where(EARLY,abs(up-dn)/2/Q,0.); sa=np.where(EARLY,np.maximum(abs(y['mul']-y['add'])/2,abs(hi-mid)),0.)          # second reference (3.5-9 MeV spectrum) disagrees with the edge: the whole difference is the error
        P=np.zeros((2,NT)); eP=P.copy()
        for a,nm in enumerate(('fit','height')):
            A=PU[f'a_{tg}_{nm}']; V=PU[f'v_{tg}_{nm}']; i=II[c]; v=np.array([i,-i*i]); P[a,:26]=A@v; eP[a,:26]=np.einsum('i,kij,j->k',v,V,v)**.5
        P[:,24:]=P[:,23:24]; p=P.mean(0); ep=np.hypot(eP.min(0),abs(P[0]-P[1])/2); ep=np.maximum(ep,.003)
        c3=pd.read_csv(f'c3_{tg}.csv'); rf=np.ones(NT); rf[:24]=c3[('r_par','r_ded')[c]].to_numpy(); rc=np.ones(NT); rc[:24]=c3.r_fit; ef=np.zeros(NT); ef[:24]=c3[('e_par','e_ded')[c]].to_numpy(); sf=np.where(EARLY,abs(rc-1),0)          # PSA - mine, whole difference
        n0=mid/(1+p); st=N.sum(0)**.5/Q/(1+p); sy=np.sqrt((sg/mid)**2+(sa/mid)**2+(ep/(1+p))**2+sf**2+.0075**2)*abs(n0); nd[c]=dict(n0=n0,st=st,sy=sy,p=p,ep=ep,rf=rf,ef=ef,mid=mid,sg=np.hypot(sg,sa)/mid,nog=y['nog'],hi=hi,b=b,N=N,Q=Q)
        for i in range(8):
            for k in range(NT): BARR.append(dict(target=tg,cls=('par','ded')[c],bar=BAR[i],lo_us=TB[k],hi_us=TB[k+1],rate=(.5*(N[i,k]+cn['add'][0][i,k])/Q-b[k]/8)/(1+p[k]),stat=N[i,k]**.5/Q/(1+p[k])))
    r=nd[1]['n0']/nd[0]['n0']; er=r*np.hypot(nd[0]['st']/nd[0]['n0'],nd[1]['st']/nd[1]['n0']); pr=(1+nd[1]['p'])/(1+nd[0]['p']); epr=pr*np.hypot(nd[0]['ep'],nd[1]['ep']); ms=nd[1]['mid']/nd[0]['mid']; ok={}
    for c in(0,1):
        d=nd[c]; C1=(abs(r-1)<.10)|((er>.05)&(abs(r-1)<2*er)); C2=(d['p']<.30)&((abs(ms-pr)<2*np.hypot(epr,er))|(abs(ms-pr)<.05)); C3=(abs(d['rf']-1)<.07)|(abs(d['rf']-1)<2*d['ef']); C4=d['sg']<.15; a=C1&C2&C3&C4; q=TB[:-1]<1000; t=a.copy(); 
        for k in range(NT-2,-1,-1):
            if TB[k]<1000: t[k]=a[k]&(t[k+1] or TB[k+1]>=1000)
        ok[c]=t; nd[c].update(C1=C1,C2=C2,C3=C3,C4=C4,t=t)
    for c in(0,1):
        d=nd[c]
        for k in range(NT): R.append(dict(lo_us=TB[k],hi_us=TB[k+1],E_hi_eV=(72.2985*19.5/TB[k])**2,E_lo_eV=(72.2985*19.5/TB[k+1])**2,target=tg,pulse_type=('parasitic','dedicated')[c],count_per_7e12=d['n0'][k],stat=d['st'][k],syst=d['sy'][k],trusted=int(d['t'][k]),uncorrected=d['nog'][k],gain_corrected=d['mid'][k],pileup_share=d['p'][k],pileup_err=d['ep'][k],background=d['b'][k],psa_over_mine=d['rf'][k],err_psa_over_mine=d['ef'][k],gain_syst_rel=d['sg'][k],hi_ref_count=d['hi'][k],ded_over_par=r[k],err_ded_over_par=er[k],**{x:int(d[x][k]) for x in('C1','C2','C3','C4')}))
R=pd.DataFrame(R); 
# combined: weighted mean of the trusted classes, common systematic = mean
for (tg,lo),g in R.groupby(['target','lo_us'],sort=False):
    h=g[g.trusted==1]; h=h if len(h) else g; w=1/(h['stat']**2+(.01*h.count_per_7e12)**2); m=(h.count_per_7e12*w).sum()/w.sum(); q=g.iloc[0].to_dict(); q.update(pulse_type='combined',count_per_7e12=m,stat=(h['stat']**2*w**2).sum()**.5/w.sum(),syst=max((h['syst']*w).sum()/w.sum(),abs(h.count_per_7e12.max()-h.count_per_7e12.min())/2),trusted=int(g.trusted.max())); 
    for x in('uncorrected','gain_corrected','pileup_share','pileup_err','psa_over_mine','C1','C2','C3','C4'): q[x]=np.nan
    R=pd.concat([R,pd.DataFrame([q])],ignore_index=True)
R['common_scale_err']=.055; R.to_csv(OUTD+'data_time.csv',index=False,float_format='%.5g'); pd.DataFrame(BARR).to_csv('data_bars.csv',index=False,float_format='%.5g')
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
for tg in TG:
    print(tg); x=R[R.target==tg]; a,b,c=[x[x.pulse_type==p].set_index(x[x.pulse_type==p].lo_us.round(1)) for p in('parasitic','dedicated','combined')]
    print(pd.DataFrame(dict(par=a.count_per_7e12,sp=a['stat'],yp=a['syst'],tp=a.trusted,ded=b.count_per_7e12,sd=b['stat'],yd=b['syst'],td=b.trusted,both=c.count_per_7e12,s=c['stat'],y=c['syst'],raw_p=a.uncorrected,Pp=a.pileup_share,Pd=b.pileup_share,d_p=a.ded_over_par,C_p=a.C1.astype(int).astype(str)+a.C2.astype(int).astype(str)+a.C3.astype(int).astype(str)+a.C4.astype(int).astype(str),C_d=b.C1.astype(int).astype(str)+b.C2.astype(int).astype(str)+b.C3.astype(int).astype(str)+b.C4.astype(int).astype(str))).round(3).to_string())
    for lo,hi,nm in((10,160,'10-178 us'),(177,1000,'178-1000 us'),(56,177,'56-178'),(1000,20000,'1-20 ms')):
        q=c[(c.lo_us>=lo-.1)&(c.lo_us<hi-1)]; print('  sum',nm,'%.1f +- %.1f +- %.1f'%(q.count_per_7e12.sum(),(q['stat']**2).sum()**.5,q['syst'].sum()),'uncorrected par %.1f ded %.1f'%tuple(z[(z.lo_us>=lo-.1)&(z.lo_us<hi-1)].uncorrected.sum() for z in(a,b)))
