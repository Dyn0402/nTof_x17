"""sp.py -- own reading of CapGam/ENSDF per capture (raw json) for the elements asked: lines, multiplicity, energy sum over Q (isotopes by abundance x sigma, renormalised to covered isotopes), 3-8 MeV energy against EGAF and ENDF of refs.csv"""
import json,glob,numpy as np,pandas as pd
D='/media/ucla/work/ntof_pass2/holistic3/xs/cap/dl/'; R=pd.read_csv('../gamma10/refs.csv')
# own constants: isotope, abundance %, sigma0 b, Sn MeV
I=dict(Al=[(27,100,.231,7.7251)],Fe=[(54,5.845,2.25,9.2979),(56,91.754,2.59,7.6461),(57,2.119,2.48,10.0446),(58,.282,1.28,6.5810)],Cu=[(63,69.15,4.50,7.9160),(65,30.85,2.17,7.0658)],Si=[(28,92.223,.177,8.4736),(29,4.685,.101,10.6092),(30,3.092,.107,6.5875)],Ca=[(40,96.94,.41,8.3628),(42,.647,.68,7.9329),(43,.135,6.2,11.1311),(44,2.086,.88,7.4148)],Cl=[(35,75.76,43.55,8.5796),(37,24.24,.433,6.1079)],Mn=[(55,100,13.36,7.2703)])
S={'Al':'AL','Fe':'FE','Cu':'CU','Si':'SI','Ca':'CA','Cl':'CL','Mn':'MN'}; O=[]
for el,L in I.items():
    T=W=m=E=Q=h38=h311=0
    for a,ab,s,q in L:
        w=ab*s; T+=w; f=[x for c in(el,S[el]) for x in glob.glob(f'{D}g_{a}{c}__*.json')]
        if not f: print(el,a,'no file, share of captures',round(w,2)); continue
        j=json.load(open(sorted(f)[0])); e=[];i=[];mi=0
        for g in j['gammaRecords']:
            en=g['energy'].get('value'); ai=g.get('absoluteIntensity',{}).get('value')
            if en is None or ai is None: mi+=1; continue
            e.append(float(en)/1e3); i.append(float(ai)/100)
        e,i=np.array(e),np.array(i); W+=w; m+=w*i.sum(); E+=w*(e*i).sum(); Q+=w*q; k=(e>3)&(e<8); h38+=w*(e*i)[k].sum(); h311+=w*(e*i)[e>3].sum(); t=np.argsort(-i*e)[:3]; print(el,a,f[0].split('/')[-1],'lines',len(e),'without I',mi,'sum/Q %.3f'%((e*i).sum()/q),'top',[(round(float(e[x]),3),round(float(i[x]*100),1)) for x in t])
    r=R[R.el==el].set_index('src'); g=r.loc['CapGam']; x=dict(el=el,mult=m/W,sum_over_Q=E/Q,covered=W/T,E3_8=h38/W,gamma10_mult=g['mult'],gamma10_sum=g['sumQ'],gamma10_E3_8=g['E3-5']+g['E5-8'])
    for s in('EGAF','ENDF','G4 11.4.3'): x[s+'/CapGam']=(r.loc[s,'E3-5']+r.loc[s,'E5-8'])/x['E3_8'] if s in r.index else np.nan
    O.append(x)
O=pd.DataFrame(O).round(3); O.to_csv('spectra.csv',index=False); print(O.to_string(index=False))
