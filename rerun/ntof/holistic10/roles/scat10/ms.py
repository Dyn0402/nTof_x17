"""T1: same second electrons through the set-up with different scattering models. gate |slope|<.5, chord <.45, track wall deposit > WT"""
import glob,numpy as np,pandas as pd,os,sys
C='ev tr par arm kind x y z ux uy uz ke w bx by bz'.split(); CAP=np.array([-12.2,-35.,-5.7]); AX=np.array([-.082,1.,.097]); AX/=np.linalg.norm(AX); WT=.10
ph=pd.read_csv(os.path.expanduser('~/.cache/scat10/soft.ph'),sep=' ',names='ev kind x y z ux uy uz ke'.split()); KE=ph.ke.to_numpy(); n1=len(ph); PER=1e6/4.5e6
def load(f):
    d=pd.read_csv(f,sep=' ',names=C); d=d[d.par==0].copy(); a=d.arm.to_numpy(); P=d[['x','y','z']].to_numpy(); U=d[['ux','uy','uz']].to_numpy(); n=np.where(a>=2,2,0); l=2-n; r=np.arange(len(d)); q=np.abs(U[r,n]); D=np.abs(P[r,n]-CAP[n]); y=P[:,1]+35
    d['tl']=U[r,l]/q; d['th']=U[:,1]/q; d['cl']=(P[r,l]-CAP[l]-AX[l]*y)/D; d['ch']=y/D; d['R']=np.maximum((d.tl-d.cl).abs(),(d.th-d.ch).abs()); d['ke0']=KE[d.ev%n1]; return d
if __name__=='__main__':
    O=[]; H={}
    for m in ('ss','opt4','gs','wvi','opt0','pen'):
        f=[x for x in sorted(glob.glob(f'run/{m}_[1-9].txt')) if ' s ' in open(x[:-3]+'log').read()[-200:] or 'TIME' in open(x[:-3]+'log').read()[-400:]]
        if not f: continue
        d=pd.concat([load(x) for x in f]); N=len(f)
        for lab,k in (('.3-1.5 MeV',d.ke0.between(.3,1.5)),('.2-20 MeV',d.ke0>0)):
            x=d[k&(d.cl.abs()<.45)&(d.ch.abs()<.45)]; g=x[(x.tl.abs()<.5)&(x.th.abs()<.5)]; gw=g[g.w>WT]; o=dict(model=m,runs=N,E=lab,in_gas=len(x),wall=(x.w>WT).sum(),gate_wall=len(gw),off2=(gw.R>.2).sum(),off3=(gw.R>.3).sum()); O.append(o)
            if lab[1]=='2': H[m]=np.histogram(gw.R,np.arange(0,1.01,.05))[0]/N
    O=pd.DataFrame(O); 
    for c in ('in_gas','wall','gate_wall','off2','off3'):
        ref=O[O.model=='ss'].set_index('E')[[c,'runs']]; v=O[c]/O.runs; rv=O.E.map(ref[c]/ref.runs); O[c+'_r']=(v/rv).round(3); O[c+'_e']=(v/rv*np.sqrt(1/O[c]+1/O.E.map(ref[c]))).round(3)
    print(O.to_string()); O.to_csv('ms.csv',index=False); pd.DataFrame(H).assign(lo=np.arange(0,1,.05)).to_csv('ms_hist.csv',index=False)
    print('share off .2 / .3 in gate+wall'); print(O.assign(s2=O.off2/O.gate_wall,s3=O.off3/O.gate_wall)[['model','E','s2','s3']].round(3).to_string())
