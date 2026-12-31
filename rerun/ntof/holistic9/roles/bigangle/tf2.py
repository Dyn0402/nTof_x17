import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('tf.py').read())
AX=np.array([-.082,1,.097]); AX/=np.linalg.norm(AX); CAP=np.array([-12.2,-35,-5.7]); s=q.copy(); rg=np.random.default_rng(3)
P1,P2=[s[['gx'+i,'gy'+i,'gz'+i]].to_numpy()-CAP for i in '12']; D1,D2=[s[['px'+i,'py'+i,'pz'+i]].to_numpy() for i in '12']
# measured direction spread as in the model: .02 rad
D1,D2=[(lambda d:d/np.linalg.norm(d,axis=1)[:,None])(d+rg.normal(0,.02,d.shape)) for d in (D1/np.linalg.norm(D1,axis=1)[:,None],D2/np.linalg.norm(D2,axis=1)[:,None])]
def ax(P,D): n=np.cross(D,AX); n/=np.linalg.norm(n,axis=1)[:,None]; return (P*n).sum(1)
n=np.cross(D1,D2); nn=np.linalg.norm(n,axis=1); w0=P1-P2; s['doca']=np.abs((w0*n).sum(1))/nn; b=(D1*D2).sum(1); d_=(D1*w0).sum(1); e_=(D2*w0).sum(1); S=(b*e_-d_)/(1-b*b); T=(e_-b*d_)/(1-b*b); V=(P1+D1*S[:,None]+P2+D2*T[:,None])/2; pe=V-(V@AX)[:,None]*AX; s['vax']=np.linalg.norm(pe,axis=1); s['vy']=V[:,1]; s['c1']=ax(P1,D1); s['c2']=ax(P2,D2); s['pair']=[''.join(sorted(l.replace('>',''))) for l in s.lab]
O2=pd.DataFrame(O); sel=dict((('all',lambda z:z.doca>-1),('near <20/<60',lambda z:(z.doca<20)&(z.vax<60)),('doca<20 60-150',lambda z:(z.doca<20)&z.vax.between(60,150)),('doca<20 150-350',lambda z:(z.doca<20)&z.vax.between(150,350)),('doca 20-40',lambda z:z.doca.between(20,40)),('doca 40-100',lambda z:z.doca.between(40,100)),('doca>100',lambda z:z.doca>100),('|c1|<45',lambda z:z.c1.abs()<45),('|c1|>45',lambda z:z.c1.abs()>45),('both<45',lambda z:(z.c1.abs()<45)&(z.c2.abs()<45)),('c1<45,c2>45',lambda z:(z.c1.abs()<45)&(z.c2.abs()>45)),('c1>45,c2<45',lambda z:(z.c1.abs()>45)&(z.c2.abs()<45)),('both>45',lambda z:(z.c1.abs()>45)&(z.c2.abs()>45)),*[(p,(lambda p:lambda z:z.pair==p)(p)) for p in ('AB','AD','BC','CD')]))
O2['model_counters']=[s.n[sel[k](s)].sum() for k in O2.sel]; O2['n_mc']=[int(sel[k](s).sum()) for k in O2.sel]; O2['r_prompt']=O2.prompt/O2.model_capsule; O2['r_late']=O2.late/O2.model_counters; print(O2.drop(columns=['eprompt']).round(2).to_string()); O2.round(3).to_csv('tf.csv',index=False)
# published cuts
hh=lambda z:(z.doca<20)&((z.Vy+35).abs()<45)
for a,b in ((0,20),(20,60),(60,100),(100,150),(150,350)): 
    k=hh(r)&r.vax.between(a,b); km=(R.doca<20)&(R.vy.abs()<45)&R.vax.between(a,b); kc=(s.doca<20)&(s.vy.abs()<45)&s.vax.between(a,b); f_=fit(r.dl[k]); print('published ring',a,b,int(k.sum()),'prompt %.1f+-%.1f late %.1f+-%.1f'%f_,'| capsule %.1f counters %.1f'%(R.w[km].sum(),s.n[kc].sum()))
for nm,k in (('runs<120',r.f.str.extract(r'run_(\d+)')[0].astype(int)<120),('runs>=120',r.f.str.extract(r'run_(\d+)')[0].astype(int)>=120),('ms<40',r.ms<40),('ms>=40',r.ms>=40)): print(nm,int(k.sum()),np.round(fit(r.dl[k]),0))
m=r.groupby('lab').late.transform('median'); print('zeros = median per arm pair only:',np.round(fit((r.late-r.lab.map(r[nr].groupby('lab').late.median()))),0))
core=core[np.abs(core)<2.5]; P=K(rng.choice(core,40000)+rng.normal(0,.25,40000)); print('narrower prompt template',np.round(fit(r.dl),0)); core=np.r_[core,core*1.3]; P=K(rng.choice(core,40000)+rng.normal(0,.6,40000)); print('wider',np.round(fit(r.dl),0))
for lo,hi in ((60,150),(150,350)): 
    k=hh(r)&r.vax.between(lo,hi); km=(R.doca<20)&(R.vy.abs()<45)&R.vax.between(lo,hi); kc=(s.doca<20)&(s.vy.abs()<45)&s.vax.between(lo,hi); a,ea,c,ec=fit(r.dl[k]); print('RING',lo,hi,int(k.sum()),np.round([a,ea,c,ec,R.w[km].sum(),s.n[kc].sum()],1), 'D second',int((k&(r.arm2=='D')).sum()))
r[['doca','vax','Vy','c1','c2','h1','h2','phi','open','arm1','arm2','pair','lab','ms','dl','mv2']].to_parquet('tf_data.parquet'); s[['doca','vax','vy','c1','c2','pair','lab','dt','n']].to_parquet('tf_counters.parquet')
np.savez('tmpl.npz',B=B,P=P,L=L)
