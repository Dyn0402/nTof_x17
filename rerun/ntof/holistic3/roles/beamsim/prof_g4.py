"""prof_g4.py [tag ...] -- radial profile at 19.5 m (hall_g4 runs), 13.6-100 MeV neutrons weighted with flux(file)/dump x 12B cross section; optical against transmitted/scattered; what a ring of carbon at the wrap sees.  -> prof_<tag>.csv, prof_<tag>.npz (2D maps)"""
import sys,glob,json,os; sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/hall_g4','/media/ucla/work/ntof_pass2/holistic2/yield','/home/dylan/PycharmProjects/nTof_x17']
import numpy as np,pandas as pd; from records import REC
W='/media/ucla/work/ntof_pass2/holistic3/beamsim/'; RUN='/media/ucla/work/nTof_x17/gamma_flash/hall_g4/runs/'
import flux_compare as X
from fold import shapes
os.chdir('/media/ucla/work/ntof_pass2/holistic2/yield'); S=shapes(); os.chdir(W)
b=np.geomspace(5e6,1e9,24); bc=np.sqrt(b[1:]*b[:-1]); num=lambda y:np.array([(np.nan_to_num(y)*X.dl)[(X.ec>=lo)&(X.ec<hi)].sum() for lo,hi in zip(b[:-1],b[1:])])
corr=num(X.F['published file'])/num(X.F['dump 4.5.1 optical (ours)'])           # file / dump
def load(tag,classes,run=RUN,plane=1):
    out=[]; nev={}
    for c in classes:
        D=[]; n=0
        for f in sorted(glob.glob(f'{run}{tag}/{c}_*.rec')):
            if not os.path.exists(f[:-4]+'.json'): continue
            r=np.fromfile(f,REC); D.append(r[(r['kind']==1)&(r['id']==plane)]); n+=json.load(open(f[:-4]+'.json'))['events']
        D=np.concatenate(D); nev[c]=n; out.append((c,D))
    return out,nev
if __name__=='__main__':
    src=json.load(open('/media/ucla/work/nTof_x17/gamma_flash/hall_g4/source/source_summary.json'))['classes']
    for tag in(sys.argv[1:] or ['ours_shielding']):
        P,nev=load(tag,['a3','a4']); Q=[]
        for c,D in P:
            D=D[(D['pdg']==2112)&(D['E']>13.6)&(D['uz']>0)]; w=D['w']*src[c]['n_kept']/nev[c]*7/8.5/2        # to 7e12 p and the right number of primaries
            Q.append(pd.DataFrame(dict(r=np.hypot(D['x'],D['y'])*10,x=D['x']*10,y=D['y']*10,E=D['E'],w=w,srcE=D['srcE'],direct=(D['gen']==0)&(D['fvol']<0),prim=D['gen']==0,evt=D['evt'],t=D['t'],ux=D['ux'],uy=D['uy'])))
        Q=pd.concat(Q); Q['wf']=Q.w*np.interp(np.log(Q.srcE*1e6),np.log(bc),corr); s=np.interp(Q.E,*S['TALYS-1.6'],left=0,right=S['TALYS-1.6'][1][-1]); Q['ws']=Q.wf*s
        re=np.array([0,2,4,6,8,9,10,11,12,13,14,15,16,18,20,22,25,30,40,50,70,100,150,200,300,500,1000,1500]); A=np.pi*(re[1:]**2-re[:-1]**2)
        rows=[]
        for i in range(len(A)):
            m=(Q.r>=re[i])&(Q.r<re[i+1]); d=m&Q.direct; rows.append(dict(r0=re[i],r1=re[i+1],f_all=Q.ws[m].sum()/A[i],f_direct=Q.ws[d].sum()/A[i],err=np.sqrt((Q.ws[m]**2).sum())/A[i],n=int(m.sum()),flu_all_cm2=Q.wf[m].sum()/A[i]*100,flu_dir_cm2=Q.wf[d].sum()/A[i]*100))
        R=pd.DataFrame(rows); R['scat/direct']=R.f_all/R.f_direct-1; R.to_csv(f'prof_{tag}.csv',index=False); print(tag); print(R.round(4).to_string())
        tot=Q.ws.sum(); print('weighted sum all',tot,'direct',Q.ws[Q.direct].sum(),'within 45 mm',Q.ws[Q.r<45].sum(),'direct centroid',np.average(Q.x[Q.direct],weights=Q.ws[Q.direct]),np.average(Q.y[Q.direct],weights=Q.ws[Q.direct]))
        for lo,hi in((13.6,20),(20,30),(30,50),(50,100),(100,1e4)):
            m=(Q.E>lo)&(Q.E<hi); g=lambda q:Q.wf[m&q].sum(); print(f'{lo}-{hi} MeV per 7e12: direct {g(Q.direct):.3g} other r<22 {g(~Q.direct&(Q.r<22)):.3g} 22-50 {g(~Q.direct&(Q.r>=22)&(Q.r<50)):.3g} direct 22-50 {g(Q.direct&(Q.r>=22)):.3g} 50-1000 {g((Q.r>=50)&(Q.r<1000)):.3g}')
        g=np.arange(-45,46); np.savez(f'prof_{tag}.npz',all=np.histogram2d(Q.x,Q.y,[g,g],weights=Q.ws)[0],direct=np.histogram2d(Q.x[Q.direct],Q.y[Q.direct],[g,g],weights=Q.ws[Q.direct])[0]); Q.to_parquet(f'prof_{tag}.parquet')
