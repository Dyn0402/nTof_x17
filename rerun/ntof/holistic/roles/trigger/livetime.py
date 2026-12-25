"""livetime.py -- live-time fraction and dead-time-free trigger rate against time since flash, every sub-run, per intensity class, from the recorded triggers alone.
After each trigger DREAM is dead until F = start of the previous event's read-out + 197 us (model of busy.c). A time is counted live from F + 15 us; a trigger is counted if it falls in counted-live time.
-> livetime_sub.csv (run, subrun, cls, lo, hi, nb, protons, ms_total, live_ms, k_live, k_all), livetime.csv (campaign)"""
import glob,os,re,ctypes,numpy as np,pandas as pd
H='/media/ucla/work/ntof_pass2/holistic/'; open('rel.c','w').write('''#include <math.h>
/* F = time at which a further trigger can be accepted after trigger i; W = 1 if set by the 4-per-1172-us limit */
void rel(long n,const double*D,const long*b,double s0,double s1,int M,double P,int nbuf,double*F,int*W){long s=0;static double st[2000000];static int w[2000000];
for(long i=0;i<n;i++){if(i==0||b[i]!=b[i-1])s=i;double x=D[i]+s0;int c=0;if(i>s&&st[i-1]+s1>x){x=st[i-1]+s1;c=w[i-1];}if(i-M>=s&&st[i-M]+P>x){x=st[i-M]+P;c=1;}st[i]=x;w[i]=c;long j=i-nbuf+1;F[i]=j>=s?st[j]+s1:0;W[i]=j>=s?w[j]:0;}}''')
os.system('gcc -O2 -shared -fPIC -o /tmp/rel_trig2.so rel.c -lm'); L=ctypes.CDLL('/tmp/rel_trig2.so'); p=np.ctypeslib.ndpointer; d_=ctypes.c_double; L.rel.argtypes=[ctypes.c_long,p('f8'),p('i8'),d_,d_,ctypes.c_int,d_,ctypes.c_int,p('f8'),p('i4')]
E=np.r_[1.05,1.2,1.5,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,25,28,32,36,40,45,50,55,60,65,70,74.]; R=[]
def nbuf(run): return 2 if run in ('run_79','run_81') else 1      # the read-out configuration changed at the 27 July access
def free(t,b,nb,s0=8.5,s1=197.,M=4,P=1172.):
    F=np.zeros(len(t)); W=np.zeros(len(t),'i4'); L.rel(len(t),t,b,s0,s1,M,P,nb,F,W); return F,W
def intervals(t,b,nb,g0=10.,g1=70.):               # certified-live interval after each trigger [us]; guard g1 where the 4-per-1172-us limit (smeared by ~50 us) acts
    F,W=free(t,b,nb); a=np.maximum(F+np.where(W>0,g1,g0),t+5); nx=np.r_[t[1:],np.inf]; nx[np.r_[b[1:]!=b[:-1],True]]=np.inf; return a,nx
Z=pd.read_parquet('zero.parquet') if os.path.exists('zero.parquet') else None       # triggers without any DREAM hit, absent from combined_hits and the slims
def addzero(e,n):
    if Z is None: return e
    r=n.split('_'); z=Z[(Z.run==int(r[1]))&(Z['sub']==r[2]+'_'+r[3])&(Z.ntof==int(r[4]))]; return pd.concat([e,pd.DataFrame(dict(eventId=z.eventId.astype('int64'),bunch=z.bunch.astype('int64'),t_pred_ns=z.t_ms*1e6,is_flash=0,zero=1))],ignore_index=True).sort_values(['bunch','t_pred_ns'])
if __name__=='__main__':
    for f in sorted(glob.glob(H+'match/slimev/*_events.parquet')):
        n=os.path.basename(f)[:-15]; r=n.split('_'); e=pd.read_parquet(f,columns=['eventId','bunch','t_pred_ns','is_flash']).sort_values(['bunch','t_pred_ns']); e=addzero(e,n); B=pd.read_parquet(f[:-15]+'_bunches.parquet'); B=B[(B.has_beam>0)&(B.intensity_e10>50)&(B.fitted>0)]
        fl=e.groupby('bunch').is_flash.max(); B=B[B.bunch.isin(fl.index[fl>0])]
        for c,q in (('par',B[B.intensity_e10<600]),('ded',B[B.intensity_e10>=600])):
            x=e[e.bunch.isin(q.bunch)]
            if not len(x): continue
            t=np.maximum(x.t_pred_ns.to_numpy()/1e3,0); b=x.bunch.to_numpy().astype('i8'); a,nx=intervals(t,b,nbuf('_'.join(r[:2]))); ok=(nx>a)&np.isfinite(nx); tn=nx[ok]/1e3; ta=np.sort(t/1e3)
            en=np.minimum(nx,75000.)
            for lo,hi in zip(E[:-1],E[1:]):
                lv=np.clip(np.minimum(en,hi*1e3)-np.maximum(a,lo*1e3),0,None).sum()/1e3
                R.append(('_'.join(r[:2]),'_'.join(r[2:4]),r[4],c,lo,hi,len(q),q.intensity_e10.sum()*1e10,len(q)*(hi-lo),lv,((tn>=lo)&(tn<hi)).sum(),((ta>=lo)&(ta<hi)).sum()))
    R=pd.DataFrame(R,columns='run subrun ntof cls lo hi nb protons ms_total live_ms k_live k_all'.split()); R.to_csv('livetime_sub.csv',index=False)
    g=R.groupby(['cls','lo','hi'])[['nb','protons','ms_total','live_ms','k_live','k_all']].sum().reset_index(); g['live_counted']=g.live_ms/g.ms_total; g['rate_kHz']=g.k_live/g.live_ms; g['err']=g.k_live**.5/g.live_ms; g['recorded_kHz']=g.k_all/g.ms_total; g['live_fraction']=g.recorded_kHz/g.rate_kHz; g['true_per_1e12p_ms']=g.rate_kHz*g.nb/g.protons*1e12
    g.to_csv('livetime.csv',index=False); print(g.drop(columns=['protons','ms_total','live_ms','k_live','k_all']).round(4).to_string())
