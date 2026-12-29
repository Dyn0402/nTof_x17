"""band.py -- final late spectrum (all bars, leading bar, share .186, wall above 1.15 x edge) and yield against the cut, with a systematic band. -> band.csv, yield_cut.csv"""
import closure as C; from closure import *
class Sc(New):
    def __init__(s,h,shp,g=1.,w=1.): super().__init__(h,shp); s.g=g; s.w=w
    def f(s,L,b): return super().f(np.asarray(L)*s.g,b)
    def ab(s,b): return s.R.a[b]*s.w,s.R.b[b]*s.w
cen=dict(r=Sc(2,'K'),share=.186,wn='field',case='drawn')
V={'central':{},'shape H':dict(r=Sc(2,'H')),'curve without 12B':dict(r=Sc(9,'K')),'scale +1.5 %':dict(r=Sc(2,'K',1.015)),'scale -1.5 %':dict(r=Sc(2,'K',.985)),'width x1.15':dict(r=Sc(2,'K',1.,1.15)),'width x0.85':dict(r=Sc(2,'K',1.,.85)),'share .16':dict(share=.16),'share .22':dict(share=.22),'outside from track fit':dict(wn='fit'),'capsule B2':dict(case='B2'),'old tables':dict(r=Old())}
Y=[];SP=[]
for n,o in V.items():
    k={**cen,**o}; N,e,Na,bd,o2,fs=run(k['r'],None,k['share'],k['wn'],k['case']); Y.append(dict(v=n,**{str(c):N[c]/N['hw'] for c in CUT[1:]},hw=N['hw'],**{f'e{c}':e[c]/N['hw'] for c in CUT[1:]},rms6=np.std([Na[a][6.] for a in ARM],ddof=1)/N[6.]))
    d=sum(o2[b][0] for b in BARS); ed=np.sqrt(sum(o2[b][1]**2 for b in BARS)); s=N['hw']*sum(o2[b][2] for b in BARS); u=fs*sum(o2[b][3] for b in BARS); SP+=[dict(v=n,lo=EB[i],hi=EB[i+1],data=d[i],ed=ed[i],caps=s[i],out=u[i],ratio=d[i]/(s[i]+u[i])) for i in range(len(d))]
Y=pd.DataFrame(Y).set_index('v'); SP=pd.DataFrame(SP); SP.to_csv('band.csv',index=False); print(Y.round(3).to_string()); c=Y.loc['central']; o={}
pr=[('scale +1.5 %','scale -1.5 %'),('width x1.15','width x0.85'),('share .16','share .22')]; one=['shape H','curve without 12B','outside from track fit','capsule B2']
for q in[str(x) for x in CUT[1:]]: up=dn=c['e'+q]**2; 
for q in[str(x) for x in CUT[1:]]:
    v=c['e'+q]**2+sum(((Y.loc[a,q]-Y.loc[b,q])/2)**2 for a,b in pr)+sum((Y.loc[a,q]-c[q])**2 for a in one); o[q]=(c[q],v**.5)
Z=pd.DataFrame(o,index=['ratio','err']).T; Z['old']=Y.loc['old tables',Z.index]; Z.to_csv('yield_cut.csv'); print(Z.round(3)); p=SP.pivot(index='lo',columns='v',values='ratio')[list(V)]; print(p.round(3).to_string())
r=p['central']; v=sum(((p[a]-p[b])/2)**2 for a,b in pr)+sum((p[a]-r)**2 for a in one); st=SP[SP.v=='central'].set_index('lo'); pd.DataFrame(dict(ratio=r,stat=st.ed/(st.caps+st.out),syst=v**.5,old=p['old tables'])).to_csv('spectrum_ratio.csv'); print(pd.read_csv('spectrum_ratio.csv').round(3).to_string())
