"""gaincos.py -- energy scale of each set at 14.5-40 MeV from cosmic muons, all eight and six bars, one factor per set by likelihood on the spectrum (shape and rate, and shape only). Live time = bunches x window. -> printed"""
import numpy as np,contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(open('high.py').read().split('O=[]')[0])
W=dict(none=(9,19.9),B4C=(9,19.9),pre=(9,19.9),prod=(45,79)); eb=np.r_[14.5,16,18,20,23,26,30,40]
rg=np.random.default_rng(1)
for bn,bars in(('eight',range(8)),('six',[0,1,3,4,5,6])):
    c=C[C.bar.isin(bars)].E.to_numpy()
    for k,(a,b) in W.items():
        d,Q,nb=D[k]; x=d[(d.t>a)&(d.t<b)&d.bar.isin(bars)].E.to_numpy(); h=np.histogram(x,eb)[0]; f=nb*(b-a)*1e-3/Lc; G=np.arange(.85,1.2,.005); L=[];S=[]
        for g in G: m=np.histogram(c/g,eb)[0]*f; L.append((m-h*np.log(m)).sum()); q=m/m.sum(); S.append(-(h*np.log(q)).sum())   # x = true/g
        o=[]
        for z in(L,S): z=np.array(z)-min(z); ok=G[z<.5]; o.append((G[z.argmin()],(ok.max()-ok.min())/2))
        print(bn,k,'n',h.sum(),'cosmic %.0f'%(len(c[(c>14.5)&(c<40)])*f),'factor on E, rate+shape %.3f+-%.3f, shape only %.3f+-%.3f'%(*o[0],*o[1]),'rate ratio by E',(h/(np.histogram(c,eb)[0]*f)).round(2))
