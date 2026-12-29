"""place.py -- T3: Geant4 captures by place (region of ref3 build.py), hydrogen and others: amount, hard and step pulses, time shape against the beam flux (1.008-19.95 ms), and test of each shape + target trend against the missing pulses (as is, and with Geant4 rescaled by the measured hydrogen factor h(t)) -> place.csv"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('times.py').read())
import re; b_=open('../../holistic3/ref3/room2/build.py').read(); exec(b_[b_.index('REG='):b_.index("if __name__")]); t_=pd.read_parquet('../hallfe/tal.parquet'); t_=t_[t_.tb.between(24,36)]; ed=10**((np.arange(25,37)-1)/8.)/1e3
key=t_[['name','tag']].drop_duplicates(); key['reg']=[region(a,b) for a,b in zip(key.name,key.tag)]
def fine(n,tag,reg):
    if n.startswith('BackScint') : return 'bars: scintillator'
    if reg=='plastic': return 'bars: foil, tape, guide, PMT'
    if n.startswith('LiqScint') or n in('LS_Liquid',): return 'liquid: scintillator'
    if reg=='liquid': return 'liquid: vessel, tray, bottle'
    if reg=='hall': return 'hall air' if n=='World' else 'hall: '+('concrete' if tag=='concrete' else 'other')
    return reg
key['fine']=[fine(a,b,c) for a,b,c in zip(key.name,key.tag,key.reg)]; t_=t_.merge(key,on=['name','tag'])
print(key[key.reg.isin(['plastic','liquid','wall'])].groupby('fine').name.apply(lambda q:sorted(set(re.sub(r'\d+|_[ABCD]$','',x) for x in q))[:25]).to_dict())
def sh(q): x=q.groupby('tb').w.sum().reindex(range(25,36)).fillna(0).to_numpy(); return np.diff(np.interp(np.log(T),np.log(ed),np.r_[0,np.cumsum(x)]))
full={p:dict(np.load(f'../../holistic3/ref3/room2/full_{s}.npz',allow_pickle=True)) for p,s in(('none','npn'),('B4C','b4n'),('3He','nph'))}; mp=dict(zip(key.name,key.fine)); hq=tfit('Fe')
A={}
for p in PER:
    a=hq[p]; h=a[:,9]; eh=np.sqrt(a[:,1]**2+a[:,5]**2)/a[:,2]; o=O['hard',p]; A[p]=(o['m'],np.diag(o['v']+(.1*o['g'])**2+(.2*o['e'])**2)+np.outer(o['dg'],o['dg']),o['m']+o['g']*(1-h/np.average(h,weights=1/eh**2)),np.diag(o['v']+(.05*o['g'])**2+(o['g']*eh)**2+(.2*o['e'])**2)+np.outer(o['dg'],o['dg']))
R=[]; SHP={}
for f in sorted(set(key.fine)):
    for el in('H','other'):
        r=dict(place=f,cap=el); c=[]
        for p in PER:
            q=t_[(t_.per==p)&(t_.fine==f)&(t_.kind==1)&((t_.Z==1) if el=='H' else (t_.Z!=1))]; s=sh(q); c.append(s); x=full[p]; m=(x['kind']==1)&np.array([mp.get(n,'?')==f for n in x['names'].astype(str)])[x['nm']]&((x['Z']==1) if el=='H' else (x['Z']!=1)); e=x['e']; r['cap_'+p]=s.sum(); r['hard_'+p]=x['w'][m&(e>3)&(e<7)].sum(); r['step_'+p]=x['w'][m&(e>1.8)&(e<2.4)].sum()
            fl=SH[0]; k=s/fl; r['t_'+p]=(k[-3:].sum()/k[:3].sum()) if s.sum()>0 else np.nan   # per beam neutron, late (9-20) / early (1-3.6 ms)
        SHP[f,el]=c
        if min(z.sum() for z in c)>0:
            for nm,(i,j) in dict(asis=(0,1),hnorm=(2,3)).items():
                r['chiT_'+nm]=0; num=den=0; tot=[]
                for p,s in zip(PER,c):
                    m,V=A[p][i],A[p][j]; I=np.linalg.inv(V); a=s@I@m/(s@I@s); r['chiT_'+nm]+=(m-a*s)@I@(m-a*s); r[f'a_{nm}_{p}']=a*s.sum(); V2=V+np.outer(m,m)*.08**2; I=np.linalg.inv(V2); num+=s@I@m; den+=s@I@s; tot.append((m,I,s))
                a=num/den; r['chiAll_'+nm]=sum((m-a*s)@I@(m-a*s) for m,I,s in tot)
        R.append(r)
R=pd.DataFrame(R); R.to_csv('place.csv',index=False); pd.set_option('display.width',300); pd.set_option('display.max_columns',60); print(R[R.cap_3He>500][['place','cap']+[f'{a}_{p}' for a in('cap','hard','step') for p in PER]].round(1).to_string()); print(R[R.cap_3He>500][['place','cap','t_none','t_B4C','t_3He','chiT_asis','chiAll_asis','chiT_hnorm','chiAll_hnorm']].round(2).to_string())
fr={p:A[p][0]/SH[0] for p in PER}; print('missing late/early per beam neutron as is',{p:round(fr[p][-3:].sum()/fr[p][:3].sum(),2) for p in PER},'h-normalised',{p:round((A[p][2]/SH[0])[-3:].sum()/(A[p][2]/SH[0])[:3].sum(),2) for p in PER})
for tau in(0,.2,.5):
    for nm,(i,j) in dict(asis=(0,1),hnorm=(2,3)).items(): print('beam delayed',tau,nm,round(sum((lambda m,I,s:(m-(s@I@m)/(s@I@s)*s)@I@(m-(s@I@m)/(s@I@s)*s))(A[p][i],np.linalg.inv(A[p][j]),SH[tau]) for p in PER),1))
