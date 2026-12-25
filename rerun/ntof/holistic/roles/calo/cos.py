from lib import *
d=add(data(OFF)); B=pulses(OFF); T=len(B)*.08; h=d[d.hw]; print('windows',len(B),'live s',T,'Hz per arm',(h.groupby('arm').size()/T).round(2).to_dict(),'sum',round(len(h)/T,2))
e=np.array([0,3,3.5,4,5,6,7,8,9,10,12,15,20,60])
for a in range(4): x=h[h.arm==a]; print(ARM[a],np.histogram(x.P,e)[0],'wall>0.76',round((x.Wm>.76).mean(),3),'>=2grp',round((x.ng>=2).mean(),3),'both bars>1',round(((x.P1>1)&(x.P2>1)).mean(),3),'sat',(x.s1+x.s2>0).mean().round(3),'liq>0',(x.l>0).mean().round(2))
# multi-arm
k=h.assign(k=h.run*10**6+h.bunch).sort_values(['k','key']); same=(k.k.diff()==0)&(k.key.diff()<200); print('second arm within 200 ns',same.sum()/T,'Hz')
