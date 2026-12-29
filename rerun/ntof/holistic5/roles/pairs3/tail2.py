"""tail2.py -- width of the kinks of crossing electrons by energy class of the second plastic, data against Geant4; mean kinks and signed offsets (A against C). -> tail2.csv, align.csv"""
import sys,os; HERE=os.getcwd(); P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; sys.path.insert(0,P2); os.chdir(P2); sys.argv=['x']
import simlib; from model3 import *; import scint_cal_snap as SC2; from lib import load
CP=np.array([-12.2,-35.,-5.7]); TH=60.
J=crossing(); J=J[((J.arm1==2)&(J.arm2==3))|((J.arm1==3)&(J.arm2==2))].reset_index(drop=True)
gain=np.mean([SC2.plastic_mV(1.,f'{a}{b}') if SC2.RESPONSE=='old' else SC2.plastic_mV(1.,f'{a}{b}',period='prod') for a in 'AC' for b in (1,2)]); print('mV per MeV',gain)
def smk(j,s,rep=4,seed=1):
    r=np.random.default_rng(seed); k=np.tile(np.arange(len(j)),rep); X=[];TT=[]
    for i,l in zip('12',(j.arm1.map({2:'A',3:'C'}),j.arm2.map({2:'A',3:'C'}))):
        P=j[[f'g{c}{i}' for c in 'xyz']].to_numpy(float)[k]; v=j[[f'p{c}{i}' for c in 'xyz']].to_numpy(float)[k]; T=np.stack([v[:,0]/v[:,2],v[:,1]/v[:,2]],1); e=np.zeros_like(T); a=l.to_numpy()[k]
        for q in 'AC': e[a==q]=simlib.err(T[a==q],q,r,'cos',s) if s is not None else 0
        T=T+e; d=np.stack([T[:,0],T[:,1],np.ones(len(T))],1)*np.sign(P[:,2])[:,None]; d/=np.linalg.norm(d,axis=1)[:,None]; X+=[P,d]; TT.append(T)
    do,V,c=simlib.lines(*X); v=V-CP; vax=np.linalg.norm(v-(v@simlib.AX)[:,None]*simlib.AX,axis=1); return pd.DataFrame(dict(kx=TT[1][:,0]-TT[0][:,0],ky=TT[1][:,1]-TT[0][:,1],doca=do,vax=vax,vy=v[:,1],open=np.degrees(np.arccos(np.clip(c,-1,1))),fired=(j.plas2.to_numpy()*gain>TH)[k],ke=j.ke2.to_numpy()[k],k=k))
D=load(); D=D[(D.pair=='AC')&(D.w>=0)&D.base]; o=pd.read_parquet('cache/pairs_off.parquet'); o=o[(o.pair=='AC')&(o.doca<20)&(o.vy.abs()<45)].copy(); os.chdir(HERE); q=D[D.inn].drop_duplicates(['run','sub','pid']).copy(); u=D[D.off].copy()
for z in (q,u,o): z['kx']=z.d_x2/z.d_z2-z.d_x1/z.d_z1; z['ky']=z.d_y2/z.d_z2-z.d_y1/z.d_z1
q['fired']=q.pmv2>TH; u['fired']=u.pmv2>TH; o['fired']=True
def s68(x,w): x=np.abs(x); i=np.argsort(x); c=np.cumsum(w[i]); return 1e3*x[i][min(np.searchsorted(c,.68*c[-1]),len(x)-1)]
def dw(a,b,f,sl):
    c=lambda z:z[(z.vax>=a)&(z.vax<b)&(z.open>129.1)&((z.fired==f) if f is not None else True)]; x=c(q[q.w.isin(sl)]); y=c(u[u.w.isin(sl)]); z=c(o); X=pd.concat([x,y,z]); return X,np.r_[np.ones(len(x)),-np.full(len(y),16/450),-np.full(len(z),sum(LIVE[s] for s in sl)/BOFF)],len(x)
O=[]
for n,sl in {'8-26':(0,1),'26-76':(2,)}.items():
    W=sum((J.wt*spec(J.T1.to_numpy(),F12[s])).to_numpy()*(q.w==s).sum() for s in sl)
    for f in (None,False,True):
        r=dict(win=n,plastic={None:'all',False:'silent',True:'fired'}[f])
        for a,b in ((20,60),(60,200)):
            X,w,N=dw(a,b,f,sl); r[f'n{a}']=N; T=dw(a,b,None,sl); r[f'frac{a}']=w.sum()/T[1].sum(); 
            for v in ('kx','ky'):
                rg=np.random.default_rng(1); r[f'{v}{a}']=s68(X[v].to_numpy(),w); r[f'{v}{a}e']=np.std([s68(X[v].to_numpy(),w*rg.poisson(1,len(w))) for _ in range(100)])
        for s in (None,0.,.03,.043,.06):
            m=smk(J,s); k=((m.doca<20)&(m.vy.abs()<45)&(m.vax>=20)&(m.vax<60)&(m.open>129.1)).to_numpy(); kk=k&((m.fired==f).to_numpy() if f is not None else True); ww=W[m.k]; t='true' if s is None else f's{1e3*s:.0f}'; r['mcx_'+t]=s68(m.kx.to_numpy()[kk],ww[kk]); r['mcy_'+t]=s68(m.ky.to_numpy()[kk],ww[kk]); r['mcfrac']=ww[kk].sum()/ww[k].sum(); r['mc_ke']=(ww[kk]*m.ke.to_numpy()[kk]).sum()/ww[kk].sum()
        O.append(r)
O=pd.DataFrame(O); O.to_csv('tail2.csv',index=False); pd.set_option('display.width',220); print(O.round(3).T.to_string())
# A against C: sign fixed as C minus A; offset of the two lines at the middle plane z = 0
A=[]
def al(z,nm,cut):
    z=z[(z.kx.abs()<cut)&(z.ky.abs()<cut)]; g=np.where(z.arm1=='A',1.,-1.); 
    f=lambda c,i:(z[f'p0_{c}{i}']-z[f'p0_z{i}']*z[f'd_{c}{i}']/z[f'd_z{i}']); r=dict(sample=nm,cut=cut,n=len(z))
    for c in 'xy': k=1e3*g*z['k'+c]; r['k'+c]=k.mean(); r['k'+c+'e']=k.std()/len(z)**.5; h=g*(f(c,2)-f(c,1)); r['o'+c]=h.median(); r['o'+c+'e']=1.25*h.std()/len(z)**.5
    A.append(r)
for cut in (.05,.1,.2):
    al(o[o.vax<200],'muons beam off, 0-200 mm',cut); al(q[(q.vax>=20)&(q.vax<200)&(q.w<2)],'crossing 8-26 ms, 20-200 mm',cut); al(q[(q.vax>=20)&(q.vax<200)&(q.w==2)],'crossing 26-76 ms, 20-200 mm',cut)
A=pd.DataFrame(A); A.to_csv('align.csv',index=False); print(A.round(2).to_string())
