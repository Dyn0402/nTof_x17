"""shapes.py -- 12C(n,p)12B: all data and evaluations, and how far the EAR2 fold can move over the shapes allowed by the EAR1 integral and the differential data. -> xs_data.csv, xs_scan.csv, xs_eval.csv, fig_xs.png, fig_sens.png
Data: EXFOR tables; Wantz et al 2026 (arXiv:2611.16075) Fig. 8 read by eye from the figure (+-0.6 mb); n_TOF DE-E (arXiv:2507.11227 Table 2)."""
import sys,os,numpy as np,pandas as pd,glob; sys.dont_write_bytecode=True; Y='/media/ucla/work/ntof_pass2/holistic2/yield/'; sys.path.insert(0,Y); H=os.getcwd(); os.chdir(Y); from fold import shapes,W,E as EF,F as FF,D as DF; S=shapes(); os.chdir(H)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ex=lambda n:np.loadtxt(glob.glob(Y+f'xs/exfor/n_C012_residual_005012__*{n}*')[0],comments='#',ndmin=2)[:,[0,2,3]]
DA={n:ex(k) for n,k in(('Kellogg 1953','Kellogg'),('Kreger 1959','Kreger'),('Rimmer 1968','Rimmer'),('Ablesimov 1971','Ablesimov'),('Bobyr 1973','Bobyr'))}
p=[np.loadtxt(glob.glob(Y+f'xs/exfor/n_C012_xs_{m}__*Pillon-2376800*')[0],comments='#')[:,[0,2,3]] for m in(600,601)]; DA['Pillon 2017']=np.array([(e,s+(q:=p[1][np.isclose(p[1][:,0],e)])[:,1].sum(),np.hypot(d,np.sqrt((q[:,2]**2).sum()))) for e,s,d in p[0]])
DA['Wantz 2026']=np.array([(15.97,19.8,2.7),(16.4,23.2,3.4),(17.8,49.,7.3),(18.3,35.,5.4),(18.8,32.6,5.4),(19.35,31.6,4.8),(19.95,37.2,5.4),(20.55,36.8,4.7),(21.15,30.,4.5),(21.8,30.8,4.4),(22.5,32.,4.6),(23.2,29.2,4.5),(23.95,23.8,3.9),(24.75,21.2,3.7),(25.6,13.8,3.2),(26.45,17.6,3.7),(27.35,14.2,3.1)])
ZU=np.array([(16,18.4,2.2),(17,28.4,1.8),(18,46.6,3.4),(19,40.,4.6),(20,53.3,3.9),(21,69.9,3.2),(22,75.3,2.8),(23,69.1,2.6),(24,67.3,3.5),(25,52.7,3.5)])
pd.concat([pd.DataFrame(v,columns=['E_MeV','sigma_mb','err_mb']).assign(data=k) for k,v in {**DA,'n_TOF DE-E 2025, all protons':ZU}.items()]).to_csv('xs_data.csv',index=False)
# EAR1 and EAR2 as linear functionals on a common grid
g=np.geomspace(13.6,1e4,6001); dl=np.gradient(np.log(g)); w1=W(g)*g*dl; f2=np.interp(g,EF,FF,right=0)*dl; f2*=(FF*DF)[EF>13.6].sum()/f2.sum()
F0=2.283e7; N1,s1=68.5,68.5*np.hypot(.07,.08)     # 7 % measurement (4.8), 8 % weighting function (their Sect. 5.4)
rows=[]
for n,s in S.items(): y=np.interp(g,*s,left=0,right=0 if s[0][-1]<900 else s[1][-1]); a,b=(w1*y).sum(),(f2*y).sum(); lo=g<28; rows.append(dict(evaluation=n,peak_mb=s[1].max(),N_EAR1=a,EAR1_measured_over_it=N1/a,EAR2_fold=b,fold_over_present=b/F0,fold_scaled_over_present=b*N1/a/F0,share_of_EAR1_below_28=(w1*y)[lo].sum()/a,share_of_EAR2_below_28=(f2*y)[lo].sum()/b))
R=pd.DataFrame(rows); print(R.round(3).to_string()); R.to_csv('xs_eval.csv',index=False)
nodes=np.array([13.7,14.5,15.3,16.,16.6,17.3,18.,19.,20.,21.,22.,23.,24.,25.5,27.5,31.,36.,43.,55.,75.,110.,200.,1000.]); T=S['TALYS-1.6']; L0=np.log(np.maximum(np.interp(nodes,*T),.3)); L0[-1]=np.log(.3); L0[0]=np.log(.15); lg=np.log(g); ln=np.log(nodes)
sig=lambda v:np.exp(np.interp(lg,ln,v))
def run(sets,ear1=True,n=160000,seed=1,smooth=.5,kel=True):
    d=[(k,np.array(DA[k])) for k in sets]; corr={'Wantz 2026':.08,'Pillon 2017':.05,'Kreger 1959':.12,'Bobyr 1973':.15,'Rimmer 1968':.15,'Ablesimov 1971':.1}; r=np.random.default_rng(seed); m=len(nodes); k=len(d)
    def lp(x):
        v,c=x[:m],x[m:]; q=(v-L0); o=-.5*((np.diff(q,2)/smooth)**2).sum()-.5*(q/1.5)@(q/1.5)-.5*(c**2).sum(); y=sig(v)
        for i,(nm,a) in enumerate(d): t=np.interp(a[:,0],g,y)*np.exp(corr[nm]*c[i]); e=np.hypot(a[:,2],.12*a[:,1]); o-=.5*(((a[:,1]-t)/e)**2).sum()/max(1,len(a)/12)
        if kel: o-=.5*((np.interp(90,g,y)-4.93)/2.)**2
        if ear1: o-=.5*(((w1*y).sum()-N1)/s1)**2
        return o
    x=np.r_[L0,np.zeros(k)]; l=lp(x); C=np.diag(np.r_[np.full(m,.04),np.full(k,.3)])**2*1.; ch=[]; out=[]; Lc=np.linalg.cholesky(C)
    for i in range(n):
        z=x+Lc@r.normal(size=m+k)*(.5 if i>20000 else 1); q=lp(z)
        if np.log(r.random())<q-l: x,l=z,q
        ch.append(x)
        if i in(8000,20000,40000): Lc=np.linalg.cholesky(np.cov(np.array(ch[i//2:]).T)*2.38**2/(m+k)*(4 if i>=20000 else 1)+1e-7*np.eye(m+k))
        if i>45000 and i%40==0: y=sig(x[:m]); out.append(((w1*y).sum(),(f2*y).sum(),(f2*y)[g<28].sum(),(w1*y)[g<28].sum(),*x[:m]))
    return np.array(out)
new=['Wantz 2026','Pillon 2017','Kreger 1959','Bobyr 1973','Ablesimov 1971']; CH={}; rows=[]
for nm,a in (('EAR1 + data without Rimmer',(new,True)),('EAR1 + Rimmer only',(['Rimmer 1968','Ablesimov 1971'],True)),('EAR1 + all data',(new+['Rimmer 1968'],True)),('EAR1 only, shape free',([],True)),('data without Rimmer, no EAR1',(new,False)),('Rimmer only, no EAR1',(['Rimmer 1968','Ablesimov 1971'],False)),('EAR1 + data, rougher shapes',(new,True,160000,2,1.2)),('EAR1 + data, no 90 MeV point',(new,True,160000,3,.5,False))):
    o=run(*a); CH[nm]=o; q=np.percentile(o[:,1]/F0,[2.5,16,50,84,97.5]); rows.append(dict(constraint=nm,f2p5=q[0],f16=q[1],f50=q[2],f84=q[3],f97p5=q[4],N_EAR1=np.median(o[:,0]),EAR2_below28_over_present=np.median(o[:,2])/F0,ratio_fold_per_EAR1_atom_sd=np.std(o[:,1]/o[:,0])/np.mean(o[:,1]/o[:,0])))
Q=pd.DataFrame(rows); print(Q.round(3).to_string()); Q.to_csv('xs_scan.csv',index=False)
rr=f2/w1/(F0/N1); print('EAR2 per EAR1 atom, relative to the present fold, by energy:'); [print(e,round(float(np.interp(e,g,rr)),2),end=' | ') for e in(14,15,16,18,20,22,25,28,32,40,50,70,100,150,200,300)]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False}); fig,ax=plt.subplots(1,2,figsize=(12.4,4.8),gridspec_kw=dict(width_ratios=[1.15,1]))
co={'Kreger 1959':'#2a9d5c','Rimmer 1968':'#8d8fb5','Ablesimov 1971':'#e08a2e','Bobyr 1973':'#8c2d2d','Pillon 2017':'#28a6c9','Wantz 2026':'k','Kellogg 1953':'#b04fb0'}
o=CH['EAR1 + data without Rimmer'][:,4:]; e=np.geomspace(13.7,200,400); B=np.percentile(np.exp([np.interp(np.log(e),ln,v) for v in o[::4]]),[16,50,84],axis=0)
for a in ax:
    a.fill_between(e,B[0],B[2],color='#2a6fbb',alpha=.2,lw=0,label='Allowed by EAR1 and the data (68 %)')
    for n,c,l in(('TALYS-1.6','#2a6fbb','TALYS-1.6 (EAR1 paper), used'),('ENDF/B-VIII.0','.35','ENDF/B-VIII.0'),('JENDL/HE-2007','#a0793d','JENDL/HE-2007'),('TENDL-2010','#c6a8d8','TENDL-2010'),('G4-Binary','#c8553d','Geant4 Binary'),('G4-Bertini','#e8a598','Geant4 Bertini'),('G4-INCL','#d98fb0','Geant4 INCL++')): a.plot(*S[n],color=c,lw=1.3,ls='-' if 'G4' not in n else '--',label=l)
    for n,v in DA.items(): a.errorbar(v[:,0],v[:,1],yerr=v[:,2],fmt='o',ms=3,lw=.7,color=co[n],label=n)
ax[0].errorbar(ZU[:,0],ZU[:,1],yerr=ZU[:,2],fmt='s',ms=3.5,mfc='none',color='#a08a20',lw=.7,label='n_TOF ΔE–E 2025 (all protons)'); ax[0].set(xlim=(13,32),ylim=(0,82),xlabel='Neutron energy (MeV)',ylabel='¹²C(n,p)¹²B cross section (mb)'); ax[1].set(xscale='log',yscale='log',xlim=(13.5,200),ylim=(.5,100),xlabel='Neutron energy (MeV)'); ax[1].legend(frameon=False,fontsize=7,ncol=2,loc='lower left'); fig.tight_layout(); fig.savefig('fig_xs.png',dpi=150)
fig,a=plt.subplots(figsize=(7.2,4.8)); a.plot(g,f2/dl/2.4e5/1.,color='none'); y=np.interp(g,*T,right=0); a.plot(g,np.cumsum(w1*y)/(w1*y).sum(),color='#c8553d',label='EAR1: share of ¹²B made below this energy'); a.plot(g,np.cumsum(f2*y)/(f2*y).sum(),color='#2a6fbb',label='EAR2: the same'); a.plot(g[g<300],rr[g<300],color='.3',lw=1.2,label='EAR2 atoms per EAR1 atom, relative to the mean'); a.axhline(1,color='.85',lw=.8,zorder=0); a.set(xscale='log',xlim=(13.6,300),ylim=(0,2.),xlabel='Neutron energy (MeV)'); a.set_xticks([15,20,30,50,100,200]); a.set_xticklabels([15,20,30,50,100,200]); a.legend(frameon=False); fig.tight_layout(); fig.savefig('fig_sens.png',dpi=150)
