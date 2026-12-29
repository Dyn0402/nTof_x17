"""final.py -- hard pulses from added and retagged metal = captures (neutron runs below 2 eV / share below 2 eV) x hard pulses per capture (iron cascades from the same volumes); base contribution of the same parts subtracted; compared with hard's missing pulses in size, target ratio, time and topology. -> final.csv, final_time.csv"""
from anas import *
MISS={'none':(75,138),'B4C':(168,231),'3He':(589,648)}
def eff(t):
    x,_=load([t]); n=int(re.search(r'events (\d+)',open(f'logs/{t}.log').read()).group(1)); R,R2=meas(x,1.,np.full(len(x['ev']),'g',dtype=object)); h=R['g','hard']; f=lambda a,b:(R['g',a]/R['g',b],np.sqrt(R['g',a]/R['g',b]*(1-min(1,R['g',a]/R['g',b]))/R['g',b])) if R['g',b]>0 else (np.nan,np.nan)
    return dict(run=t,n=n,eff=h/n,e=np.sqrt(h)/n,P=f('p6','s6'),same=f('same','hard'),other=f('oth','hard'),soft_hard=R['g','soft']/h if h else np.nan)
EF={k:eff(t) for k,t in dict(post='p_post_3He',cham='p_cham_3He',col='p_col_3He',screw='p_screw_3He',up='g_up_3He',uniform_post='g_post_3He',uniform_cham='g_cham_3He').items()}
for k,v in EF.items(): print(k,{a:(tuple(np.round(b,4)) if isinstance(b,tuple) else (round(b,5) if isinstance(b,float) else b)) for a,b in v.items()})
DC=pd.read_csv('decades.csv').set_index(['per','grp']).th; CO=pd.read_csv('tshape.csv').set_index(['per','tb'])['corr']
G=[('steel posts 130 kg','S3',r'xfe3','post','frame'),('screws, PMT shields 20 kg','S1',r'xfe1','screw','frame'),('vacuum chamber, window flange as steel','S1',r'pf_(chamber|joint_top|window)','cham','chamber, window flange'),('upper pipe as steel','S1',r'photo_pipe_up','up','upper pipe'),('column plates and bases as steel','S1',r'photo_col_.*_(plate|base)$','col','columns')]
H='/media/ucla/work/ntof_pass2/holistic3/ref3/room2/'; W0=ana.npulse(.001,2); R=[]; TM=[]; TE=np.array([1.0079,1.6,2.4,3.6,5,7,9,11,14,19.95])
MI=pd.read_csv(HD+'missing.csv')
for per,s in(('none','npn'),('B4C','b4n'),('3He','nph')):
    x=dict(np.load(H+f'full_{s}.npz',allow_pickle=True)); t=x['t']/1e6; q=(x['e']>3)&(x['e']<7)&(t>1.0079)&(t<19.95); nm=x['names'].astype(str)[x['nm'][q]]; w=x['w'][q]
    for lab,v,rx,ek,dg in G:
        f=glob.glob(f'sim/{v}_{per}_*_tally.csv'); n=sum(int(re.search(r'events (\d+)',open(f"logs/{os.path.basename(a)[:-10]}.log").read()).group(1)) for a in f); c=defaultdict(float); N=0.
        for a in f:
            for r in csv.DictReader(open(a)):
                if r['kind']=='1' and re.match(rx,r['name']) and int(r['Z'])>12: b=int(r['tb']); c[b]+=float(r['n'])
        kap=(1/DC[per,dg]-1)/(1/DC[per,'frame']-1); raw=dict(c); c=defaultdict(float,{b:v_*(1+kap*(CO[per,b]-1)) for b,v_ in c.items() if (per,b) in CO.index}); inw=lambda b:(1. if 25<=b<35 else .45 if b==35 else 0.); k=sum(v_*inw(b) for b,v_ in c.items()); nraw=sum(v_*inw(b) for b,v_ in raw.items()); cap=k*W0/n; m=np.array([bool(re.match(rx,a)) for a in nm]); base=w[m].sum(); eb=np.sqrt((w[m]**2).sum()); E=EF[ek]; h=cap*E['eff']; eh=h*np.hypot(1/max(nraw,1)**.5,E['e']/E['eff'])
        R.append(dict(per=per,part=lab,captures=cap,hard=h,e=eh,base=base,e_base=eb,gain=h-base,e_gain=np.hypot(eh,eb),share_of_missing=(h-base)/MISS[per][0],share_noedge=(h-base)/MISS[per][1]))
        if lab.startswith(('steel posts','vacuum')):
            ed=np.array([10**(b/8)/1000*1 for b in range(24,37)]); cu=np.r_[0,np.cumsum([c[b] for b in range(25,37)])]; h_=np.diff(np.interp(np.log(TE),np.log(ed),cu)); 
            for j in range(9): TM.append(dict(per=per,part=lab,t0=TE[j],t1=TE[j+1],frac=h_[j]/h_.sum(),e=np.sqrt(max(h_[j],1))/h_.sum()))
for per,s in(('none','npn'),('B4C','b4n'),('3He','nph')):      # doubling of what the model has: gain = base (linear, upper limit)
    x=dict(np.load(H+f'full_{s}.npz',allow_pickle=True)); t=x['t']/1e6; q=(x['e']>3)&(x['e']<7)&(t>1.0079)&(t<19.95); nm=x['names'].astype(str)[x['nm'][q]]; w=x['w'][q]; Z=x['Z'][q]; VP=VR[VR.per==per]
    con=np.array([a.startswith(('fluka_floor','fluka_wall','fluka_roof','room_floor')) and 'bpe' not in a for a in nm])
    pb=pd.read_csv(f'inv_{per}.csv'); pk=pd.read_csv('perkg.csv'); pk=pk[(pk.per==per)&(pk.Z==26)&(pk.d0==1000)].iloc[0]; pbk=pb[pb.id.str.startswith(('pile_','pf_'))&(pb.mat=='Pb')].kg.sum()*7.85/11.35
    for lab,m,k in (('all cables x 2',np.isin(nm,VP[VP.why.str.startswith('cables')].id.unique()),1.),('electronics x 2',np.isin(nm,VP[VP.why.str.startswith('electronics')].id.unique()),1.),('rack, stand, lift gear x 2',np.isin(nm,VP[VP.why.str.startswith('rack')].id.unique()),1.),('reinforcing steel, 100 kg per m3 of concrete',con&(Z==26),.0426/.014)):
        b=k*w[m].sum(); R.append(dict(per=per,part=lab,captures=np.nan,hard=np.nan,e=np.nan,base=w[m].sum(),e_base=np.sqrt((w[m]**2).sum()),gain=b,e_gain=k*np.sqrt((w[m]**2).sum()),share_of_missing=b/MISS[per][0],share_noedge=b/MISS[per][1]))
    R.append(dict(per=per,part='all lead pieces of the pile are steel',gain=pbk*pk.per_kg,e_gain=pbk*pk.e_kg,share_of_missing=pbk*pk.per_kg/MISS[per][0],share_noedge=pbk*pk.per_kg/MISS[per][1]))
R=pd.DataFrame(R); PL={'screws, PMT shields 20 kg','all cables x 2','electronics x 2','rack, stand, lift gear x 2','reinforcing steel, 100 kg per m3 of concrete'}; R['not_contradicted']=R.part.isin(PL); R.to_csv('final.csv',index=False)
for nme,m in (('possible',R.not_contradicted),('everything, also against documents and photos',~R.part.str.startswith('steel posts'))): print(nme,R[m].groupby('per').agg(gain=('gain','sum'),e=('e_gain',lambda v:(v**2).sum()**.5),share=('share_of_missing','sum'),noedge=('share_noedge','sum')).round(2).to_string())
print(R.round(3).to_string())
TM=pd.DataFrame(TM); TM.to_csv('final_time.csv',index=False)
