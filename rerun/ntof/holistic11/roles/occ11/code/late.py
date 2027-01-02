"""late.py -- ROOM1231 (round 10) at 20 us - 3 ms: plastic pulses, arm triggers and arm triggers with a track, per us and 7e12 p; compared with the raw n_TOF pulses of round 8. -> late_counts.csv"""
import sys,os,numpy as np,pandas as pd,uproot
H='/media/ucla/work/ntof_pass2/'; sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17',H+'holistic3/room',H+'holistic2/escale',H+'holistic9/refsoft']; import ana; from ntof_calorimetry import scint_cal as sc
D=H+'holistic10/room10/eos/prod/'; U=H+'holistic11/occ11/'
TB=np.array([22,33,50,75,100,200,400,1000,3000.]); AW=dict(A=29.,B=37.,C=40.,D=40.); PT=dict(A=120.,B=142.,C=160.,D=137.); G='DBAC'; PER=dict(h='pre',n='none')
def jobs():
    J=[]
    for l in open(H+'holistic10/room10/condor/prod.sub'):
        f=l.split()
        if len(f) in(7,8) and f[1].isdigit(): J.append((f[0],int(f[1]),float(f[3]),float(f[4]),f[-1]))
    return J
def load(t):   # t: 'h' or 'n'
    c=U+f'late_{t}.parquet'
    if os.path.exists(c): return pd.read_parquet(c)
    J=[j for j in jobs() if j[0].split('_')[0] in(t,'e'+t) and os.path.exists(D+j[0]+'_clu.root')]; n={}; O=[]
    for j in J: n[j[0].split('_')[0],j[2]]=n.get((j[0].split('_')[0],j[2]),0)+j[1]
    for a,k,lo,hi,opt in J:
        N=ana.halo_n(opt,lo,hi) if '--halo@' in opt else ana.npulse(lo,hi); x=uproot.open(D+a+'_clu.root')['clu'].arrays(['ev','arm','t','g','p','kind','Z','vol','ntr','dca','ke','tu','tv','E0'],library='np'); m=x['t']<3.1e6; 
        d=pd.DataFrame({q:x[q][m] for q in('ev','arm','t','kind','Z','vol','ntr','dca','ke','tu','tv','E0')}); 
        for i in range(4): d[f'g{i}']=x['g'][m,i]
        d['p0'],d['p1']=x['p'][m,0],x['p'][m,1]; d['w']=N/n[a.split('_')[0],lo]; d['src']=a.split('_')[0]+a.split('_')[1]; O.append(d)
    d=pd.concat(O,ignore_index=True); d.to_parquet(c); return d
def bars(d,per,r):   # smeared plastic MeV per bar
    out=[]
    for a in range(4):
        q=d.arm.to_numpy()==a
        for b in(0,1):
            n=f'{G[a]}{b+1}'; e=d[f'p{b}'].to_numpy()[q]; E=np.zeros(len(e)); k=e>1e-3; E[k]=sc.plastic_MeV(sc.smear_mV(e[k],n,r,period=per),n,period=per)[0]; out.append((q,b,E))
    return out
if __name__=='__main__':
    R=[]; r=np.random.default_rng(1)
    for t in'hn':
        d=load(t); per=PER[t]; w=d.w.to_numpy(); tm=d.t.to_numpy()/1e3; print(t,len(d),d.groupby('src').w.agg(['size','first']).round(3).T.to_string())
        EP=np.zeros((len(d),2))
        for q,b,E in bars(d,per,r): EP[q,b]=E
        g=d[['g0','g1','g2','g3']].max(1).to_numpy(); edge=np.array([[sc.plastic_MeV(np.array([PT[G[a]]]),f'{G[a]}{b+1}',period='prod')[0][0] for b in(0,1)] for a in range(4)]); tr=((EP>edge[d.arm]).any(1))&(g>.3); tk=tr&(d.ntr>0).to_numpy(); ca=tk&(np.abs(d.dca)<20).to_numpy()
        for lo,hi in zip(TB[:-1],TB[1:]):
            m=(tm>=lo)&(tm<hi); s=lambda v,n:((w*v)[m].sum()/n/(hi-lo),(w*w*v)[m].sum()**.5/n/(hi-lo))
            for k,v,n in(('plastic>1',(EP>1).sum(1),8),('plastic>3',(EP>3).sum(1),8),('plastic>7',(EP>7).sum(1),8),('arm',tr,4),('arm+track',tk,4),('arm+track<20mm',ca,4)): a,e=s(v,n); R.append(dict(target=t,t0=lo,t1=hi,what=k,val=a,err=e))
    R=pd.DataFrame(R); R.to_csv('../late_counts.csv',index=False); print(R.assign(s=R.val.map('{:.4f}'.format)+'+-'+R.err.map('{:.4f}'.format)).pivot(index=['target','what'],columns='t0',values='s').to_string())
