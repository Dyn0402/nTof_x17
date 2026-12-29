"""pred.py -- the prediction of 27Al captures in the capsule: energy dependence (3He shadow), height with time, tracked share against birth height"""
import numpy as np,pandas as pd,sys
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17'); from ear2_beam import flux
q=pd.read_parquet('../captrk/cappts.parquet'); n,e=flux.per_pulse(); ec=np.sqrt(e[1:]*e[:-1]); t=lambda E:19.65/np.sqrt(2*E*1.602177e-19/1.674927e-27)*1e3
print('columns ok; cap_y range',q.cap_y.min(),q.cap_y.max(),'E',q.neutron_E_eV.min(),q.neutron_E_eV.max())
NS=n[(ec>=.001)&(ec<=.05)].sum(); print('flux 1-50 meV per pulse %.3e'%NS,'; per ms at 8.5, 10, 12, 16:',[float(((n)[(t(ec)>a)&(t(ec)<a+1)]).sum()) for a in(8,10,12,16)])
Eb=np.array([.0015,.003,.005,.0075,.0105,.015,.02,.028,.036,.05]); w=q.weight
# neutrons in each energy bin: sample drawn from the flux? use the weights of the spectrum
m=(ec[:,None]>Eb[:-1])&(ec[:,None]<Eb[1:]); nn=(n[:,None]*m).sum(0)
for lab,s in(('all',q.cap_y>-999),('lower half y<-35',q.cap_y<-35),('upper',q.cap_y>=-35),('y<-60 (nose)',q.cap_y<-60),('y>-10',q.cap_y>-10)):
    c=np.histogram(q.neutron_E_eV[s],Eb,weights=w[s])[0]*NS/3.2e6; tm=t(np.sqrt(Eb[1:]*Eb[:-1])); print(f'{lab:18s}',np.round(c/nn/tm*1e6,1),' captures per neutron per ms x1e6')
print('t centre',np.round(tm,1)); 
for a,b in((8,10),(10,12),(12,16),(16,25)): k=t(q.neutron_E_eV).between(a,b); print(a,b,'height mean, median, share y>-35:',np.average(q.cap_y[k],weights=w[k]).round(1),q.cap_y[k].median().round(1),np.average(q.cap_y[k]>-35,weights=w[k]).round(3))
s=pd.read_parquet('../captrk/simtrk.parquet',columns=['arm','oy','seed','job','event','own_p']); s=s.drop_duplicates(['arm','job','seed','event']); 
# decay points of the cascade sample = cappts drawn by weight: tracked per capture against electron birth height only
h=np.arange(-80,31,15.); cp=np.histogram(q.cap_y,h,weights=w/w.sum())[0]
for a in(2,3): z=np.histogram(s.oy[s.arm==a],h)[0]/4/240; print('arm','DBAC'[a],'tracked/1e5 by birth height / share of captures',(z/cp).round(1),'capture share',cp.round(3))
r=pd.read_parquet('../captrk/room_clu.parquet'); r=r[r.name.fillna('').str.startswith('He3Cap')&(r.Z==13)&(r.kind==1)]
print('room clusters from capsule Al',len(r))
for a,b in((1,2),(2,3),(3,5),(5,8),(8,10),(10,12),(12,16),(16,25)):
    k=r.ms.between(a,b); W=r.w[k]*r.trig[k]; c=((n)*(t(ec)))[(t(ec)>a)&(t(ec)<b)].sum(); print(a,b,'room own triggers from capsule Al per pulse %.2f +- %.2f'%(W.sum(),(W**2).sum()**.5),' / (n x t) x1e6 %.2f +- %.2f'%(W.sum()/c*1e6,(W**2).sum()**.5/c*1e6),'mean y',np.average(r.y[k],weights=W).round(1))
