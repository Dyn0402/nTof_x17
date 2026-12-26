from slow import *
t,q,span,W=load(); print('pulses',len(t),'windows on/off',W['on'].sum(),(~W['on']).sum())
for r in (224608,224626,224678): tw=W['t'][W['run']==r]; g=gap(tw,t); print(r,'gap of first window to the last known pulse [min]',g.min()/60, 'index 28Al',index(tw[:1],t,q,T28))
