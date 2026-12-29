"""h4d.py -- mean life of pure-12B samples above 7.5-9 MeV against threshold and the gain loss at 20 ms they ask for (counts corrected with the measured slope of the late spectrum)"""
from h4b import *
h=B.H[:,:,:,B.ts(40,79)][...,0].sum((0,1,3,4)); C=lambda e:h[B.EB[:-1]>=e-1e-6][:-3].sum()
for E in((7.5,13.),(8.,13.),(8.5,13.),(9.,13.)):
    n0,n1,n2=[h[B.es(e,13.)].sum() for e in(E[0]-.5,E[0],E[0]+.5)]; sl=E[0]*np.log(n2/n0)/1.; D0=B.data
    for g,Tr in((0,20),(-.3,20),(-.3,1000),(-.6,20),(-.9,20)):
        def dat(**k):
            D=D0(**k); T=D['T']; tm=(T[1:]+T[:-1])/2; D=dict(D); D['n']=D['n']/(1+(-sl)*.01*g*np.exp(-(tm-20)/Tr)); return D
        B.data=dat; o=fit(t=(20,79),E=E,tail=False); B.data=D0; print(E,'slope %.1f'%sl,'gain',g,'% at 20 ms, T',Tr,'tau %.2f+-%.2f chi2 %.0f/%d'%(o['tau'],o['err'],o['chi2'],o['ndf']))
