"""shares.py -- (a) outside share of the hw triggers from every handle, split into plastic+liquid+vessel, wall and chamber; (b) the yield against the cut for several shares and both energy scales. -> shares.csv, cutscan.csv"""
import sys,io,contextlib; src=open('meas.py').read().split("if __name__")[0]; sys.argv=['meas.py','.2','ns','old']; exec(src); H=HERE+'nosheet/sim/'; CLS=('plastic','liquid','lsvessel','wall','chamber')
out=[]; old=S.P.copy(); new=pd.read_csv(HERE+'nosheet/escale/tables/plastic.csv').set_index('bar'); RES={}
for sc,tab in(('old',old),('new',new)): S.P=tab; RES[sc]=(data(),{k:sim(k,H) for k in CLS+('drawn','A2','B2')})
D,A=RES['new']; hw=lambda k,B=A:np.mean([B[k][a,'hw'] for a in ARM]); P=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/geant/field/production.csv').set_index('cls'); H_=pd.read_csv('halo.csv'); H_=H_[H_.source=='floor field'].set_index('cls')
F=pd.read_csv('far/sysfit.csv').set_index('fit'); ND={}
def sh(w): c=100*hw('drawn'); t={k:w[k]*hw(k) for k in CLS}; T=c+sum(t.values()); return {'inner':(t['plastic']+t['liquid']+t['lsvessel'])/T,'wall':t['wall']/T,'chamber':t['chamber']/T,'total':sum(t.values())/T}
field={k:P.carbon_g[k]/9062.2 for k in CLS}; rows=[]
print('hw triggers per 1000 decays',{k:round(1e3*hw(k),3) for k in A})
rows.append(dict(handle='scattered in the set-up (geant), prediction',**sh({k:100*P.rel_caps[k] for k in CLS}))); CP=723.5
for dec in(700.,): rows+=[dict(handle='floor field + scattered, prediction (TALYS)',**sh({k:100*H_.total[k]/dec for k in CLS})),dict(handle='floor field + scattered, prediction (TENDL)',**sh({k:100*(H_.halo_tendl[k]+H_.scattered[k])/dec for k in CLS}))]
f2=7.4989/19.611
for n in('base','carbon + free chamber','no wall','no plastic','inward x0.7','inward x1.3'): q=F.loc[n]; g=lambda s:0 if pd.isna(q.get('dec_'+s,0)) else 100*q['dec_'+s]/q.dec_caps; rows.append(dict(handle='far tracks: '+n+f' (chi2 {q.chi2:.0f})',**sh(dict(plastic=g('plastic'),liquid=g('liquid'),lsvessel=f2*g('liquid'),wall=g('wall'),chamber=g('chamber')))))
tw=pd.read_csv('twoarm.csv'); tw=tw[tw.sheet=='without'].set_index('cls')
for nm,col,v,e in(('opposite arms','opp_pct',.128,.014),('adjacent arms','adj_pct',.084,.013)):
    w=field; t={k:w[k]*hw(k) for k in('plastic','liquid','lsvessel')}; m=sum(t[k]*tw[col][k] for k in t)/sum(t.values()); rows.append(dict(handle=nm+f' (sim {m:.2f} % per trigger)',inner=v/m,e=e/m))
pw=pd.read_csv('pwall_fit_new.csv')
for c in('even field','halo + scattered','plastic only'):
    q=pw[(pw.comp==c)&(pw.arm=='all')].iloc[0]; w=field if c=='even field' else dict(H_.total) if c[0]=='h' else dict(plastic=1.,liquid=0,lsvessel=0,wall=0,chamber=0); t={k:w[k]*hw(k) for k in CLS}; T=sum(t.values()); s=q.share_const; rows.append(dict(handle='P(wall), '+c,inner=s*(t['plastic']+t['liquid']+t['lsvessel'])/T,wall=s*t['wall']/T,chamber=s*t['chamber']/T,total=s,e=max(abs(q.share_raw-s),abs(q.share_t30-s),q.e_const)))
R=pd.DataFrame(rows); R.to_csv('shares.csv',index=False); print(R.round(3).to_string()); C=[]
for sc,(D,A) in RES.items():
    for share in(.12,.155,.186,.21,.25):
        q={ec:sum(field[k]*np.array([A[k][a,ec] for a in ARM]) for k in CLS) for ec in CUT}; f=share*sum(D[a,'hw'] for a in ARM)/q['hw'].sum()
        for c in('drawn','A2','B2'):
            y={ec:np.mean([(D[a,ec]-f*q[ec][i])/A[c][a,ec] for i,a in enumerate(ARM)]) for ec in CUT}; C.append(dict(scale=sc,share=share,case=c,**{'d_'+str(k):v for k,v in y.items()},**{'rel_'+str(k):v/y['hw'] for k,v in y.items() if k!='hw'}))
C=pd.DataFrame(C); C.to_csv('cutscan.csv',index=False); print(C.round(3).to_string())
