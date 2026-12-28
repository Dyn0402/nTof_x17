import json,numpy as np
from vol import Va,Vc
b=json.load(open('joint.json')); a,sd=b['base'],b['sd']; V=lambda l,q:a[q]*l**3
bar=np.pi*1.06**2*4
for nm,l,el in (('May',1.0,.013),('mean of May and July',1.022,.018)):
    v=V(l,'V'); w=v-Va-.05; e=np.hypot(3*el*v,np.hypot(sd['V'],.02*v)); wb=a['V_barrel']*l*l-bar; eb=np.hypot(2*el*a['V_barrel'],np.hypot(sd['V_barrel'],.01*18))
    print(nm,'V %.1f wrap %.1f+-%.1f = x%.2f drawn %.2f; mass at 1.5: %.1f+-%.1f extra over 6.5: %.1f; 40 mm barrel wrap %.1f+-%.1f (drawn %.2f) ends %.1f (drawn %.2f)'%(v,w,e,w/(Vc-Va),Vc-Va,1.5*w,1.5*e,1.5*w-6.5,wb,eb,np.pi*4*(1.15**2-1.06**2),w-wb,Vc-Va-np.pi*4*(1.15**2-1.06**2)))
    print('   OD barrel %.2f belly %.2f waist %.2f shoulder %.2f neck %.2f nose5 %.1f nose10 %.1f L %.1f'%tuple(l*a[q] for q in ('barrel','belly','waist','shoulder','neck','nose5','nose10','L')), '1.2 mm wrap liner OD %.1f: wrap %.1f cm3'%(l*a['barrel']-2.4,w-(Va*((l*a['barrel']/10-.24)/2.12)**2-Va)))
