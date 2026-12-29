"""early.py -- room's early comparison again with a wide coincidence window: pair lists of role early (dt within +-100 ns), window +-W around the peak, accidentals from the side bands 60-100 ns on both sides; W = 12 (round 3), 30, 40. Singles, scale, gains, 12B subtraction and Geant4 numbers as in room/base.py (base_data.csv, base_mc.csv). -> early.csv"""
import os,sys; os.environ['XSW']='1'; import numpy as np,pandas as pd
src=open('/media/ucla/work/ntof_pass2/holistic3/room/base.py').read(); src=src[:src.index("    R=[]\n    for per in PER:")]; src=src.replace("if __name__=='__main__':","if 1:"); exec(src)
OUT='/media/ucla/work/ntof_pass2/holistic4/pwall/'
def pairsW(per,b,t0,t1,W):
    p,Q=PL[per]; q=p[(p['arm']=='ABCD'.index(b[0]))&(p['bar']==int(b[1]))&(p['w1']+p['w2']>=AW[b[0]])]; h,x=np.histogram(q['dt'][(q['t']>2)],np.arange(-100,101,2)); c=x[h.argmax()]+1; c=np.median(q['dt'][(q['t']>2)&(np.abs(q['dt']-c)<8)]); q=q[(q['t']>=t0)&(q['t']<t1)]; e=inv(q['p'],g(per,b)*P.k[b],P.c[b]*GN[per,b]); d=q['dt']-c; o=[]
    def cnt(k):
        key=np.stack([q['bunch'][k],np.round(q['t'][k]*1e4),q['p'][k]],1); _,i=np.unique(key,axis=0,return_index=True); E=e[k][i]; return np.array([((E>3)&(E<8)).sum(),(E>eg[b]).sum()],float)
    lim=95-abs(c)
    if W==12: pk=cnt(np.abs(d)<12); s=(cnt(np.abs(d-60)<12)+cnt(np.abs(d+60)<12))/2
    else: pk=cnt(np.abs(d)<W); a=(np.abs(d)>50)&(np.abs(d)<lim); s=cnt(a)*W/(lim-50)
    return (pk-s)/Q,pk/Q/Q,s/Q
R=[]
for W in(12,20,30,40):
    for per in PER:
        for b in BARS:
            F=PER[per][2]*fl; a,e,c=pairsW(per,b,T0,T1,W); l,_,_=pairsW('prod',b,L0,L1,W); R.append(dict(W=W,per=per,bar=b,p3=a[0]-F*l[0],trig=a[1]-F*l[1],v_p3=e[0],v_trig=e[1],acc=c[1]))
R=pd.DataFrame(R); B=pd.read_csv('base_data.csv').set_index(['per','bar']); M=pd.read_csv('base_mc.csv').set_index(['set','bar']); o=[]
for (W,per),q in R[R.bar.isin(six)].groupby(['W','per']):
    s3=sum(B.s3[per,b] for b in six); r=dict(W=W,per=per,P=q.p3.sum()/s3,eP=q.v_p3.sum()**.5/s3,trig=q.trig.sum(),acc=q.acc.sum())
    if (per,'A1') in M.index: ms=sum(M.s3[per,b] for b in six); mp=sum(M.p3[per,b] for b in six); mt=sum(M.trig[per,b] for b in six); ev=sum(M.v_p3[per,b] for b in six)**.5/mp; r.update(P_g4=mp/ms,rP=r['P']/(mp/ms),e_rP=r['P']/(mp/ms)*ev,r_trig=r['trig']/mt)
    o.append(r)
o=pd.DataFrame(o); o.to_csv(OUT+'early.csv',index=False); print(o.round(3).to_string())
