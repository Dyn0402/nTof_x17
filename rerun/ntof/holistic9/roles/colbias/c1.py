"""c1.py -- outside the holes: slope and centre of the pointing against x, data and simulation -> place of the source; budget with a linear term only, with the map, by column"""
from b1 import *
import json; MP=json.load(open('maps.json'))
def nohole(d,a,sim=False):
    x,y=(d.x,d.y) if sim else (d.x_local,d.y_local); k=(x.abs()<95)&(y>-125)&(y<60)
    if a=='C': k&=~((x>6)&(x<56))
    if a=='D': k&=~((x>-22)&(x<62))
    return d[k]
def line(x,y,u):
    B=np.stack([np.ones(len(x)),x/100,(y+30)/100],1); w=np.ones(len(u))
    for _ in range(30): c=np.linalg.lstsq(B*w[:,None],u*w,rcond=None)[0]; r=u-B@c; w=np.where(abs(r)<50,1/np.sqrt(np.maximum(abs(r),1.)),0)
    k=abs(r)<50; e=1.25*r68(r[k])/np.sqrt(k.sum()); return c,e/x[k].std()*100,e/y[k].std()*100
for a in ('ACD' if __name__=="__main__" else ''):
    D=239.6 if a!='D' else 239.1; d=data(a); d=d[d.E.between(3,9)].copy(); d['blk']=(d.run.astype(str).str[4:].astype(int)//4)%2; q=model(t,a,'full',rng); q=q[q.E.between(3,9)].copy(); q['tr']=(q.x-q.s*np.sqrt(1+q.tx**2))/D; q['u']=q.x-L[a]*q.tr; d['u']=d.x_local-L[a]*d.tanx
    d=nohole(d,a); q=nohole(q,a,True); cd=np.median(d.u); cs=np.median(q.u); f=lambda z,x,y,c:line(z[x].to_numpy(float),z[y].to_numpy(float),(z.u-c).to_numpy(float))
    A,ea,ya=f(d,'x_local','y_local',cd); S,es,ys=f(q,'x','y',cs); es*=2; ys*=2; ds=(A[1]-S[1])/100; dy=(A[2]-S[2])/100
    print(a,'n',len(d),'centre local data %.2f sim %.2f'%(cd,cs),'slope/100mm in x data %.2f sim %.2f+-%.2f -> source distance %+.1f+-%.1f mm or tan scale %+.4f | in y %.2f %.2f+-%.2f'%(A[1],S[1],es,ds*L[a],es/100*L[a],-ds,A[2],S[2],ys))
    for b in(0,1): z=d[d.blk==b]; B,_,_=f(z,'x_local','y_local',cd); print('    block',b,'slope x %.2f y %.2f'%(B[1],B[2]))
    o=d[d.blk==1]; w=(np.histogram(o.E,eb)[0]/np.maximum(np.histogram(q.E,eb)[0],1))[np.clip(np.digitize(q.E,eb)-1,0,5)]
    lin=(ds*100*o.x_local/100+dy*(o.y_local+30)).to_numpy(); mp=look(np.array(MP[a]['d_mm']),o.x_local.to_numpy(),o.y_local.to_numpy()); g=lambda u:rest(cen(u.to_numpy()),cen(q.u.to_numpy()),w)[0]
    F=(D/L[a])/np.sqrt(1+o.tanx**2); gs=lambda s:rest(cen(s.to_numpy()),cen(q.s.to_numpy()),w)[0]
    print('    rest, true lever: none %.2f linear %.2f map(all blocks) %.2f || refpoint projection: none %.2f linear %.2f map %.2f'%(g(o.u),g(o.u-lin),g(o.u-mp),gs(o.s),gs(o.s-F*lin),gs(o.s-F*mp)))
