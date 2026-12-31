# absolute: beam-off A-C lines of run_149 per elevation, East and West, against flux x geometry; floor from the fit
from fit import *
M=models(); hx=199.3
g=np.arange(-245,246,5.); X,Y=np.meshgrid(g,g,indexing='ij')
def geo(plas):                                             # area of overlap of both active planes, own trigger: wall and plastic of A or C
    out=np.zeros((2,)+SX.shape)
    act=lambda x,y,xc:(np.abs(x-xc)<hx)&(y>-181.3)&(y<180.6)
    def tr(x0,y0,a,b,sg):
        xw,yw=x0+sg*332*a,y0+sg*332*b; xp,yp=x0+sg*424*a,y0+sg*424*b; w=(np.abs(xw*sg+25)<200)&(np.abs(yw)<250); c=(-118.07,85.37) if sg>0 else (119.02,-84.42); return w&(np.abs(yp)<150)&((np.abs(xp-c[0])<100)|(np.abs(xp-c[1])<100))
    for s in(0,1):
        for i,a in enumerate(DS['sx']):
            for j in range(0,len(DS['sy']),4):
                b=(DS['sy'][j]+.0075)*(1-2*s); ok=act(X+D/2*a,Y+D/2*b,-16.35)&act(X-D/2*a,Y-D/2*b,17.3)
                if plas: ok&=tr(X,Y,a,b,1)|tr(X,Y,a,b,-1)
                out[s,i,j:j+4]=ok.sum()*25e-6/(1+a*a+b*b)**2
    return out
c=load('off'); c=c[c.run_a.astype(str)=='run_149']; T=259*300.; n=len(c); H=21.8*3600*259/260; print('lines',n,'rate Hz %.4f'%(n/H))
G=geo(True); G0=geo(False); dA=.01*.005; k=(np.abs(SX)<.5); R=[]; tot=0
def rate(I,s,G,lo,hi): z=(EL>=lo)&(EL<hi); return (I*G[s]*dA)[z].sum()*H
FL=.68; eb=[0,2.5,5,7.5,10,12.5,15,17.5,20,22.5,25,27.5]
print('el  E W | open E, real E, real W, floor(per unit eff) | eff E (floor off), eff W')
for lo,hi in zip(eb[:-1],eb[1:]):
    o=[]; 
    for s in(0,1):
        sg=1-2*s; az=np.degrees(np.arctan2(sg,SX*sg))+1.1; o.append((rate(M['open'].I(az,EL),s,G,lo,hi),rate(M['real'].I(az,EL),s,G,lo,hi),rate(M['soil'].I(az,EL),s,G,lo,hi)))
    f=rate(FL,0,G,lo,hi); q=c[(c.el>=lo)&(c.el<hi)]; e,w=(q.sy>0).sum(),(q.sy<0).sum(); pe,pw=o[0][1],o[1][1]
    R.append(dict(lo=lo,hi=hi,E=int(e),W=int(w),openE=o[0][0],openW=o[1][0],realE=pe,realW=pw,soilW=o[1][2],floor=f,eff_all=(e+w)/(pe+pw+2*f),eff_E=e/(pe+f),eff_W=w/(pw+f),eff_open=(e+w)/(o[0][0]+o[1][0])))
    print(lo,hi,e,w,'| open %.0f/%.0f real %.0f/%.0f floor %.0f | data/open %.2f, data/(real+floor) %.2f, no-floor data/real %.2f, E %.2f W %.2f | trig/geo %.2f'%(o[0][0],o[1][0],pe,pw,f,R[-1]['eff_open'],R[-1]['eff_all'],(e+w)/(pe+pw),R[-1]['eff_E'],R[-1]['eff_W'],rate(M['open'].I(az,EL),1,G,lo,hi)/rate(M['open'].I(az,EL),1,G0,lo,hi)))
S=lambda k:sum(r[k] for r in R); print('open total Hz %.3f  real %.3f  removed %.1f %%'%((S('openE')+S('openW'))/H,(S('realE')+S('realW'))/H,100*(1-(S('realE')+S('realW'))/(S('openE')+S('openW')))),'overall data/real %.2f'%(n/(S('realE')+S('realW'))))
# by |sx| (vertical slope steep) and by |tan| of the track in both views
for lo,hi in((0,.05),(.05,.1),(.1,.2),(.2,.3),(.3,.4),(.4,.5)):
    z=(np.abs(SX)>=lo)&(np.abs(SX)<hi)&(SY>.2)&(SY<.45); p=0
    for s in(0,1): sg=1-2*s; az=np.degrees(np.arctan2(sg,SX*sg))+1.1; p+=((M['real'].I(az,EL)+FL)*G[s]*dA)[z].sum()*H
    q=((c.sx.abs()>=lo)&(c.sx.abs()<hi)&(c.sy.abs()>.2)&(c.sy.abs()<.45)).sum(); print('|sx|',lo,hi,'at |sy| .2-.45: data/pred %.2f +- %.2f'%(q/p,q**.5/p))
json.dump(R,open('effabs.json','w'),indent=1)
