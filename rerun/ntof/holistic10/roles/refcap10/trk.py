"""trk.py -- off-capsule and capsule tracks of A, C from own cascades (t runs), 3-16 ms per 7e12 p: own trigger (scint_cal, prod), one track >= 20 mm in the gap, |tan|<.5, strip area, smeared with the 12B residuals, |px|>40 mm. Reconstruction .895 A, .842 C. Split by source energy, distance, element. -> trk.csv"""
import sys,glob,re,os,numpy as np,pandas as pd,uproot; from ntof_calorimetry import scint_cal as sc
B='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/refcap10/run/'; GAP={2:27.7,3:29.1}; REC={2:.895,3:.842}; O=[]; HH=[]; r=np.random.default_rng(5); os.chdir('/media/ucla/work/ntof_pass2/holistic4/captrk'); from sept26_prelim_analysis import capsule_b12 as Bc
F=[f for f in sorted(glob.glob(B+'t_3he_*_clu.root')) if 'Run Summary' in open(f.replace('_clu.root','.log')).read()]; S={'near':[f for f in F if int(re.search(r'_(\d+)_clu',f)[1])>=50],'all':[f for f in F if int(re.search(r'_(\d+)_clu',f)[1])<50]}; print({k:len(v) for k,v in S.items()})
for st,FF in S.items():
    for f in FF:
        sd=int(re.search(r'_(\d+)_clu',f)[1]); x=uproot.open(f)['clu'].arrays(['ev','p','g','arm','ntr','tu','tv','u','v','ke'],library='np'); q=np.load(B+f'src_t_{sd}.npz')
        if st=='all':
            for a in range(4):
                for b in(0,1):
                    k=np.flatnonzero((x['arm']==a)&(x['p'][:,b]>1.5)); n='DBAC'[a]+str(b+1); E=sc.plastic_MeV(sc.smear_mV(x['p'][k,b].astype(float),n,r,period='pre'),n,period='pre')[0]; e=x['ev'][k][(E>3)&(E<7)]; HH.append(pd.DataFrame(dict(w=q['w'][e]/len(FF),pt=q['pt'][e],t=q['t'][e]/1e6,lo=q['lo'][e],Z=q['Z'][e],reg=q['reg'][e])))
        for i in(2,3):
            k=np.flatnonzero((x['arm']==i)&(x['ntr']>0)); a='DBAC'[i]
            if not len(k): continue
            pr=np.mean([np.asarray(sc.triggers(x['p'][k].astype(float),x['g'][k].astype(float),a,r,period='prod')[0]) for _ in range(20)],0); e=x['ev'][k]; R=Bc.resid(a); j=r.integers(0,len(R),len(k))
            d=pd.DataFrame(dict(arm=i,st=st,pr=pr,w=q['w'][e]/len(FF),pt=q['pt'][e],t=q['t'][e]/1e6,lo=q['lo'][e],Z=q['Z'][e],reg=q['reg'][e],cap=q['cap'][e],D=np.linalg.norm(q['xyz'][e],axis=1),ke=x['ke'][k])); G=GAP[i]; X=x['u'][k]+x['tu'][k]*G+R.du.to_numpy()[j]; Y=x['v'][k]+x['tv'][k]*G+R.dv.to_numpy()[j]; tx=x['tu'][k]+R.dtu.to_numpy()[j]; ty=x['tv'][k]+R.dtv.to_numpy()[j]; d['px']=X-239.6*tx; d['ok']=(abs(X)<200)&(abs(Y)<200)&(abs(tx)<.5)&(abs(ty)<.5); d['tight']=np.maximum(abs(x['tu'][k]),abs(x['tv'][k])); O.append(d)
d=pd.concat(O,ignore_index=True); 
for i in(2,3): m=d.arm==i; d.loc[m,'px']-=np.median(d.px[m&d.cap&(d.px.abs()<80)&(d.pr>0)])
d['wt']=d.w*d.pr*d.arm.map(REC); d['off']=d.px.abs()>40; k=d[d.ok&d.t.between(3,16)&(d.pr>0)]; far=k.D>1300; er=lambda q:np.sqrt((q.groupby('pt').wt.sum()**2).sum())
# near places outside the capsule: both sets, weighted by effective tracks
nr=~k.cap&(k.D<1300)&(k.reg>0); ne=lambda q:q.wt.sum()**2/max((q.groupby('pt').wt.sum()**2).sum(),1e-30) if len(q) else 0.; A,Bn=k[nr&(k.st=='all')],k[nr&(k.st=='near')]; na,nb=ne(A),ne(Bn); print('near sets, off: all %.2f near %.2f, eff. tracks %.0f %.0f'%(A.wt[A.off].sum(),Bn.wt[Bn.off].sum(),na,nb)); f=np.where(nr,np.where(k.st=='near',nb/(na+nb),na/(na+nb)),1.); k=k.assign(wt=k.wt*f); R=[]
for nm,m in(('capsule',k.cap),('near < 2 eV',~k.cap&~far&(k.lo<1)),('near > 2 eV',~k.cap&~far&(k.lo>1)),('far < 2 eV',far&(k.lo<1)),('far > 2 eV',far&(k.lo>1)),('all',k.cap|~k.cap)):
    for i in(2,3,0): z=k[m&((k.arm==i) if i else True)]; R+=[dict(source=nm,arm={2:'A',3:'C',0:'A+C'}[i],off=z.wt[z.off].sum(),e_off=er(z[z.off]),on=z.wt[~z.off].sum(),e_on=er(z[~z.off]),n=len(z[z.off]))]
R=pd.DataFrame(R); R.to_csv('/media/ucla/work/ntof_pass2/holistic10/refcap10/trk.csv',index=False); print(R.round(3).to_string())
o=k[k.off&~k.cap]; print('by element',o.groupby('Z').wt.sum().sort_values(ascending=False).round(2).head(8).to_dict(),'by t',[round(o.wt[o.t.between(a,b)].sum(),3) for a,b in((3,5),(5,8),(8,10),(10,13),(13,16))])
h=pd.concat(HH); print('hard pulses 2.8-20 ms, cascades, not H: %.0f'%h.w.sum(),' 3-16 ms %.0f +- %.0f'%(h.w[h.t.between(3,16)].sum(),np.sqrt((h[h.t.between(3,16)].groupby('pt').w.sum()**2).sum())),'Al %.0f'%h.w[(h.Z==13)&h.t.between(3,16)].sum())
