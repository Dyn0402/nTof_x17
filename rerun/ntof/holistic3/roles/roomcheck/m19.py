from meas import *
C=cam('0515_081914503'); r=lambda *a:print(a[0],*[np.round(x) for x in a[1:]])
a=hit(C,(362.5,754),'y',-1510); b=hit(C,(512,742),'y',-1510); r('cradle foot corners',a,b,np.linalg.norm(a-b))
z=(a[2]+b[2])/2
L,R,T,B=[hit(C,p,'z',z) for p in ((353.6,670.5),(484.4,670.5),(418,616),(420.5,723))]
r('end disc L R T B',L,R,T,B,L[0]-R[0],T[1]-B[1])
for n,p in dict(base1=(554,1054),base2=(748.5,1027),base3=(735.5,915),base4=(573,936)).items(): r(n,hit(C,p,'y',-1450))
for n,p in dict(pal_front_right=(686,676),pal_left_foot=(545,684),pal_mid=(524,672)).items(): r(n,hit(C,p,'y',-1510))
for n,p in dict(disc_front=(845,1310),pump=(200,1040)).items(): r(n,hit(C,p,'y',-1445))
